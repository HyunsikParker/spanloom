"""Rebuild the Spanloom library offline from the pinned ATLAS surface shards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from spanloom.library import RELEASE, schema, to_rows, writer
from spanloom.lift import surfaces, lift, visible

ROOT = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(path):
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )


def signature():
    kernel = "_span.dll" if sys.platform.startswith("win") else "_span.so"
    files = [Path(__file__), ROOT / "surfaces.json", ROOT / "spanloom" / kernel]
    files += [
        ROOT / "spanloom" / s
        for s in ("lift.py", "mesh.py", "kernel.cpp", "library.py")
    ]
    values = [RELEASE, pa.__version__, np.__version__, *map(sha, files)]
    return hashlib.sha256(encode(values).encode()).hexdigest()


def validate_source(path, record):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != record["size"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"Missing or modified surface shard: {record['name']}")


def output_row(s, r):
    # The manifest includes patches even if they yield no usable run.
    m = s.meta
    stats = r.metrics()
    stats.update(
        patches=1,
        fibers=len(s.fibers),
        length_um=stats["arc_vx"] * m["voxel_um"],
        measured=int(np.count_nonzero(np.isfinite(r.width_vx))),
    )
    del stats["arc_vx"]
    if (
        abs(
            stats["total_px"]
            - stats["covered_px"]
            - stats["void_px"]
            - stats["overlap_px"]
        )
        > 1e-6
    ):
        raise ArithmeticError("Unaccounted interval")
    if not 0 <= stats["fibers_present"] <= stats["fibers"]:
        raise ArithmeticError("Unaccounted label")
    if not 0 <= stats["spans_present"] <= stats["spans"]:
        raise ArithmeticError("Unaccounted span")
    return {
        "id": m["id"],
        "scroll": m["scroll"],
        "scan": m["scan"],
        "level": m["scan_level"],
        "pitch_um": m["voxel_um"],
        "stats": stats,
    }


def convert(entry):
    source, record, cache, code = entry
    validate_source(source, record)
    dest = cache / record["sha256"]
    settings = dict(input_sha256=record["sha256"], signature=code)
    if dest.exists():
        check_cache(dest, settings)
        return dest
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        result = Path(tmp) / "part"
        result.mkdir()
        patch_index = result / "patches.jsonl"
        traces = result / "runs.parquet"
        count = 0

        def generate():
            nonlocal count
            with patch_index.open("x", encoding="utf-8") as f:
                for i, s in enumerate(surfaces(source)):
                    try:
                        with s.chart() as chart:
                            r = lift(chart, visible(s.fibers))
                            row = output_row(s, r)
                            row.update(source=record["name"], row=i)
                            f.write(encode(row))
                            count += row["stats"]["runs"]
                            yield from to_rows(s, r)
                    except Exception as e:
                        e.add_note(f"shard {record['name']} row {i}: {s.meta['id']}")
                        raise

        if writer(traces, generate()) != count:
            raise ArithmeticError("Run count changed during export")
        files = [fingerprint(f) for f in (traces, patch_index)]
        (result / "ok.json").write_text(
            encode(dict(settings, files=files)), encoding="utf-8"
        )
        result.rename(dest)
    return dest


def check_cache(dest, settings):
    if dest.is_symlink() or not dest.is_dir():
        raise ValueError("Invalid cache directory")
    files = [fingerprint(dest / f) for f in ("runs.parquet", "patches.jsonl")]
    if json.loads((dest / "ok.json").read_text(encoding="utf-8")) != dict(
        settings, files=files
    ):
        raise ValueError(f"Invalid cache entry {dest.name}. Use a new work directory.")


def assemble(parts, folder):
    # One row per visible run. Preserve source order within each specimen.
    out = {}
    stats = defaultdict(Counter)
    frames = defaultdict(set)
    seen = set()
    index = folder / "patches.jsonl.gz"
    with ExitStack() as stack:
        raw = stack.enter_context(index.open("xb"))
        gz = stack.enter_context(
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
        )
        for d in parts:
            with (d / "patches.jsonl").open("rb") as source:
                for line in source:
                    entry = json.loads(line)
                    name = entry["scroll"]
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,90}", name):
                        raise ValueError("Unexpected specimen ID")
                    if entry["id"] in seen:
                        raise ValueError("Repeated patch ID")
                    seen.add(entry["id"])
                    stats[name].update(entry["stats"])
                    frames[name].add((entry["scan"], entry["level"], entry["pitch_um"]))
                    gz.write(line)
                    if name not in out:
                        f = folder / (name + ".parquet")
                        if f.exists():
                            raise ValueError("Conflicting specimen names")
                        out[name] = stack.enter_context(
                            pq.ParquetWriter(
                                f,
                                schema(),
                                compression="zstd",
                                compression_level=4,
                                use_dictionary=["patch", "scroll", "scan"],
                            )
                        )
            table = pq.ParquetFile(d / "runs.parquet")
            for block in table.iter_batches(batch_size=256, use_threads=False):
                names = pc.unique(block.column("scroll")).to_pylist()
                for name in names:
                    subset = (
                        block
                        if len(names) == 1
                        else block.filter(pc.equal(block.column("scroll"), name))
                    )
                    out[name].write_batch(subset)
    records = []
    totals = Counter()
    for name in sorted(out):
        target = folder / (name + ".parquet")
        meta = pq.ParquetFile(target)
        if meta.metadata.num_rows != stats[name][
            "runs"
        ] or not meta.schema_arrow.equals(schema()):
            raise ArithmeticError("Catalog mismatch")
        totals.update(stats[name])
        frames_list = [
            dict(scan=s, level=n, pitch_um=v) for s, n, v in sorted(frames[name])
        ]
        records.append(
            dict(
                scroll=name,
                frames=frames_list,
                stats=dict(stats[name]),
                **fingerprint(target),
            )
        )
    doc = dict(
        format="spanloom/1",
        source="Qualzz20/ATLAS-30K",
        revision=RELEASE,
        license="MIT",
        index=fingerprint(index),
        totals=dict(totals),
        specimens=records,
    )
    (folder / "catalog.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return doc


def create(source, destination, cache, *, jobs=1):
    if jobs < 1 or jobs > 32:
        raise ValueError("Use between 1 and 32 workers")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not source.is_dir() or not destination.parent.is_dir():
        raise NotADirectoryError("Check source and output parent")
    records = json.loads((ROOT / "surfaces.json").read_text(encoding="utf-8"))
    if len(records) != 59 or [r["name"] for r in records] != [
        f"train-{i:05}-of-00059.parquet" for i in range(59)
    ]:
        raise ValueError("Missing or unexpected shard")
    for r in records:
        if not re.fullmatch("[a-f0-9]{64}", r["sha256"]):
            raise ValueError("Bad hash")
    code = signature()
    scratch = cache / code
    scratch.mkdir(parents=True, exist_ok=True)
    entries = [(source / r["name"], r, scratch, code) for r in records]
    parts = []
    with ExitStack() as stack:
        task = (
            map
            if jobs == 1
            else stack.enter_context(ProcessPoolExecutor(max_workers=jobs)).map
        )
        for i, folder in enumerate(task(convert, entries)):
            parts.append(folder)
            print(f"Converted {i + 1}/{len(entries)}: {records[i]['name']}", flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / "new"
        result.mkdir()
        doc = assemble(parts, result)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        result.rename(destination)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory containing the 59 original surface shards"
    )
    parser.add_argument("output", type=Path, help="New destination for the library")
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Local scratch directory for resumable builds",
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    doc = create(args.source, args.output, args.cache, jobs=args.jobs)
    print(json.dumps(doc["totals"], indent=2))


if __name__ == "__main__":
    main()
