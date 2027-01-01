"""Compare scan-box exports with an independent plane-intersection calculation."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from spanloom.window import WindowReader, save


ROOT = Path(__file__).resolve().parent
BOXES = ((33, 47, 65), (65, 95, 129), (97, 143, 193))


def through_planes(a, b, low, high):
    """Partition a line at every box plane. Keep intervals with an interior midpoint."""
    dp = b - a
    if not np.any(dp):
        return None
    cuts = [0.0, 1.0]
    for i in range(3):
        if dp[i]:
            for bound in (low[i], high[i]):
                t = (bound - a[i]) / dp[i]
                if 0 < t < 1:
                    cuts.append(t)
    cuts = sorted(set(cuts))
    inside = []
    for left, right in zip(cuts, cuts[1:]):
        c = a + dp * ((left + right) / 2)
        if all(low[i] <= c[i] <= high[i] for i in range(3)):
            inside.append((left, right))
    if not inside:
        return None
    u, v = inside[0][0], inside[-1][1]
    ends = np.stack((a if u == 0 else a + dp * u, b if v == 1 else a + dp * v))
    if not np.any(ends[0] != ends[1]):
        return None
    return u, v, ends


def select(source, excluded):
    file = pq.ParquetFile(source)
    choices = {}
    for i in range(file.num_row_groups):
        rows = file.read_row_group(
            i, columns=["patch", "key", "length_um"], use_threads=False
        ).to_pylist()
        for k, x in enumerate(rows):
            p = x["patch"]
            if p in excluded or x["length_um"] < 250:
                continue
            h = sha256(("spanloom-box-v1:" + x["key"]).encode()).digest()
            if p not in choices or h < choices[p][0]:
                choices[p] = h, i, k
    selected = sorted(choices.values())[: len(BOXES)]
    if len(selected) != len(BOXES):
        raise ValueError("Too few distinct patches")
    for (h, i, k), shape in zip(selected, BOXES):
        x = (
            file.read_row_group(
                i, columns=["key", "origin_xyz", "offset_xyz"], use_threads=False
            )
            .slice(k, 1)
            .to_pylist()[0]
        )
        center = (
            np.asarray(x["origin_xyz"]) + x["offset_xyz"][len(x["offset_xyz"]) // 2]
        )[::-1]
        start = np.maximum(0, np.rint(center).astype(int) - np.array(shape) // 2)
        yield x["key"], start, np.array(shape, dtype=int)


def reference(source, boxes):
    tables = [{} for _ in boxes]
    file = pq.ParquetFile(source)
    for block in file.iter_batches(
        batch_size=64,
        use_threads=False,
        columns=[
            "key",
            "origin_xyz",
            "offset_xyz",
            "face",
            "width_um",
            "source_t",
            "width_px",
        ],
    ):
        labels = block.column("key").to_pylist()
        orig = np.array(block.column("origin_xyz").to_pylist(), dtype=float)
        raw = block.column("offset_xyz")
        ptr = raw.offsets.to_numpy()
        ptr = ptr - ptr[0]
        shifts = raw.flatten().flatten().to_numpy().reshape(-1, 3)
        all_xyz = shifts + np.repeat(orig, np.diff(ptr), axis=0)
        # Every segment is tested, even in a row group the search index skipped.
        keep = np.ones(len(all_xyz) - 1, bool)
        keep[ptr[1:-1] - 1] = False
        begin, end = all_xyz[:-1], all_xyz[1:]
        for dest, (_, start, shape) in zip(tables, boxes):
            low = start[::-1]
            high = low + shape[::-1] - 1
            possible = keep.copy()
            for k in range(3):
                possible &= ~((begin[:, k] < low[k]) & (end[:, k] < low[k]))
                possible &= ~((begin[:, k] > high[k]) & (end[:, k] > high[k]))
            for ix in np.flatnonzero(possible):
                ref = through_planes(begin[ix], end[ix], low, high)
                if ref is None:
                    continue
                left, right, xy = ref
                row = int(np.searchsorted(ptr, ix, side="right") - 1)
                j = int(ix - ptr[row])
                s = block.column("source_t")[row].values
                sa, sb = s[j].as_py(), s[j + 1].as_py()
                tag = labels[row], j
                if tag in dest:
                    raise ValueError("Non-unique key")
                dest[tag] = (
                    (xy - low)[:, ::-1],
                    np.array([(1 - t) * sa + t * sb for t in (left, right)]),
                    left > 0 or right < 1,
                )
                dest[tag] += tuple(
                    block.column(n)[row].values[j].as_py()
                    for n in ("width_um", "width_px", "face")
                )
    return tables


def compare(crop, truth):
    keys = crop["keys"][crop["run"]].tolist()
    edge = list(zip(keys, crop["piece"].tolist()))
    if len(edge) != len(set(edge)) or set(edge) != set(truth):
        raise ValueError("Source pieces do not match the reference")
    if not edge:
        raise ValueError("Empty box at a selected vertex")
    xyz, t, boundary, um, px, face = zip(*(truth[k] for k in edge))
    for name, values in (("width_um", um), ("width_px", px), ("face", face)):
        np.testing.assert_equal(crop[name], np.asarray(values, dtype=crop[name].dtype))
    actual = crop["segments_zyx"]
    if np.any(actual < 0) or np.any(actual > crop["shape_zyx"] - 1):
        raise ValueError("Point outside crop")
    return dict(
        pieces=len(edge),
        boundary=int(np.count_nonzero(boundary)),
        runs=len(crop["keys"]),
        max_error=float(np.abs(actual - xyz).max()),
        max_t_error=float(np.abs(crop["source_t"] - t).max()),
    )


def replay(folder):
    cohort = json.loads((ROOT / "panels.json").read_text(encoding="utf-8"))
    excluded = {right["id"] for rows in cohort.values() for right in rows}
    reports = []
    with tempfile.TemporaryDirectory() as loc:
        for name in sorted(cohort):
            f = folder / (name + ".parquet")
            boxes = list(select(f, excluded))
            expected = reference(f, boxes)
            with WindowReader(f) as reader:
                for (key, start, shape), truth in zip(boxes, expected):
                    dest = Path(loc) / (str(len(reports)) + ".npz")
                    groups = len(list(reader.candidates(start, shape)))
                    save(dest, reader.read(start, shape))
                    with np.load(dest, allow_pickle=False) as arrays:
                        raw = {n: arrays[n] for n in arrays.files}
                    if str(raw["scroll"]) != name or key not in raw["keys"]:
                        raise ValueError("Missing chosen run")
                    report = compare(raw, truth)
                    reports.append(
                        dict(
                            scroll=name,
                            anchor=key,
                            start=start.tolist(),
                            shape=shape.tolist(),
                            groups=groups,
                            available=len(reader.bounds),
                            **report,
                        )
                    )
            print(name, len(boxes), "boxes checked", flush=True)
    totals = dict(
        scrolls=len(cohort),
        boxes=len(reports),
        **{
            k: sum(p[k] for p in reports)
            for k in ("pieces", "runs", "boundary", "groups", "available")
        },
        **{k: max(p[k] for p in reports) for k in ("max_error", "max_t_error")},
    )
    return dict(total=totals, boxes=reports)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("library", type=Path)
    arg.add_argument("report", type=Path)
    args = arg.parse_args()
    data = replay(args.library)
    with args.report.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data["total"], indent=2))
