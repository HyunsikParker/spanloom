"""Command-line interface. Reading and export need no compiler or network."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .library import read_runs, to_rows, writer
from .pcl import make_document


def extract(source, target):
    from .lift import surfaces, visible, lift

    census = Counter()

    def rows():
        for surface in surfaces(source):
            census["patches"] += 1
            census["fibers"] += len(surface.fibers)
            with surface.chart() as mesh:
                result = lift(mesh, visible(surface.fibers))
                census.update(result.metrics())
                yield from to_rows(surface, result)

    count = writer(target, rows())
    if count != census["runs"]:
        raise RuntimeError("Output count mismatch")
    return dict(census)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m spanloom")
    mode = parser.add_subparsers(dest="mode", required=True)
    for command, help_ in [
        ("inspect", "Summarize a local Spanloom Parquet file."),
        ("pcl", "Write a new VC3D point-collection JSON file for one scan."),
        ("build", "Convert one ATLAS-30K source shard into a new local library."),
    ]:
        p = mode.add_parser(command, help=help_)
        p.add_argument("source", type=Path)
        if command != "inspect":
            p.add_argument("output", type=Path)
        if command != "build":
            p.add_argument("--patch", help="Limit this selection to one patch ID.")
        if command == "pcl":
            p.add_argument(
                "--min-um",
                type=float,
                default=500.0,
                help="Minimum run length (default: 500 µm).",
            )
            p.add_argument(
                "--step-um",
                type=float,
                default=150.0,
                help="Maximum distance between samples (default: 150 µm).",
            )
            p.add_argument(
                "--volume-id", help="Exact catalog volume ID from metadata.json."
            )
            p.add_argument(
                "--scale-factor", type=float, help="Stored units per catalog voxel."
            )
    a = parser.parse_args(argv)
    if a.mode == "build":
        result = extract(a.source, a.output)
    elif a.mode == "inspect":
        keys = set()
        patches = set()
        frames = Counter()
        bars = missing = vertices = n = 0
        length = 0.0
        for row in read_runs(a.source, a.patch):
            n += 1
            patches.add(row["patch"])
            keys.add((row["patch"], row["fiber_index"]))
            frames[row["scan"]] += 1
            vertices += len(row["offset_xyz"])
            bars += len(row["width_um"])
            missing += row["width_um"].count(None)
            length += row["length_um"]
        result = {
            "patches": len(patches),
            "fiber_labels": len(keys),
            "runs": n,
            "vertices": vertices,
            "length_mm": length / 1000,
            "width_probes": bars,
            "unknown_widths": missing,
            "runs_by_scan": dict(frames),
        }
    else:
        doc = make_document(
            read_runs(a.source, a.patch),
            step_um=a.step_um,
            min_um=a.min_um,
            volume_id=a.volume_id,
            scale_factor=a.scale_factor,
        )
        text = json.dumps(
            doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        with a.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
        result = {
            "collections": len(doc["collections"]),
            "points": sum(len(c["points"]) for c in doc["collections"].values()),
            "frame": doc.get("coordinates", "unbound"),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"spanloom: {exc}")
