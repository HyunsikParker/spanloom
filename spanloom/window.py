"""Cut a box of sparse line labels from one scan, in the ZYX order of a CT array."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from .library import coords, schema


def _triplet(values, name, minimum):
    a = np.asarray(values)
    if (
        a.shape != (3,)
        or a.dtype.kind not in "iu"
        or np.any(a < minimum)
        or np.any(a > 2**31 - 1)
    ):
        raise ValueError(f"Expected three integers >= {minimum} for {name}")
    return a.astype(np.int64)


def clip(points, low, high):
    """Return piece IDs and the two fractions left inside a closed XYZ box."""
    a = np.asarray(points, dtype=np.float64)
    lo, hi = (np.asarray(x, dtype=np.float64) for x in (low, high))
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("Expected finite XYZ coordinates")
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.isfinite([lo, hi]).all()
        or np.any(lo > hi)
    ):
        raise ValueError("Invalid box")
    p, v = a[:-1], np.diff(a, axis=0)
    parallel = v == 0
    inside = np.all(~parallel | ((p >= lo) & (p <= hi)), axis=1)
    div = np.where(parallel, 1.0, v)
    t, u = (lo - p) / div, (hi - p) / div
    start = np.maximum(0, np.where(parallel, 0.0, np.minimum(t, u)).max(axis=1))
    stop = np.minimum(1, np.where(parallel, 1.0, np.maximum(t, u)).min(axis=1))
    ids = np.flatnonzero(inside & (stop > start) & ~parallel.all(axis=1))
    return ids, np.column_stack((start[ids], stop[ids]))


def interpolate(a, ids, ts):
    # Preserve values at the original vertices exactly, including either end
    # of a piece whose direction opposes one or more coordinate axes.
    a = np.asarray(a, dtype=np.float64)
    left, right = a[ids, None], a[ids + 1, None]
    t = ts[..., None] if a.ndim == 2 else ts
    return np.where(t == 1, right, left + (right - left) * t)


def cut(rows, frame, start_zyx, shape_zyx):
    """Pack separate segments in box-local coordinates. Adjacent rows need not meet."""
    start = _triplet(start_zyx, "start", 0)
    shape = _triplet(shape_zyx, "shape", 1)
    low, high = start[::-1], (start + shape - 1)[::-1]
    scroll, scan, level, pitch = frame
    parts = {
        "segments_zyx": (np.float64, (2, 3)),
        "source_t": (np.float64, (2,)),
        "run": (np.int64, ()),
        "piece": (np.int64, ()),
        "face": (np.int32, ()),
        "width_um": (np.float32, ()),
        "width_px": (np.float32, ()),
    }
    stacks = {k: [] for k in parts}
    keys = []
    used = set()
    for row in rows:
        if (row["scroll"], row["scan"], row["level"], row["pitch_um"]) != frame:
            raise ValueError("Mixed scan frames")
        xyz = coords(row)
        ids, t = clip(xyz, low, high)
        if not len(ids):
            continue
        if row["key"] in used:
            raise ValueError("Duplicate run key")
        used.add(row["key"])
        p = interpolate(xyz, ids, t)
        # Clamp sub-ulp noise on the boundary, then drop collapsed segments.
        p = np.clip(p, low, high)
        use = np.any(p[:, 0] != p[:, 1], axis=1)
        ids, t, p = ids[use], t[use], p[use]
        if not len(ids):
            continue
        stacks["segments_zyx"].append((p - low)[:, :, ::-1])
        stacks["source_t"].append(interpolate(row["source_t"], ids, t))
        stacks["run"].append(np.full(len(ids), len(keys), np.int64))
        stacks["piece"].append(ids)
        for key in ("face", "width_um", "width_px"):
            stacks[key].append(np.asarray(row[key], dtype=parts[key][0])[ids])
        keys.append(row["key"])
    result = dict(
        start_zyx=start,
        shape_zyx=shape,
        scroll=np.asarray(scroll),
        scan=np.asarray(scan),
        level=np.asarray(level),
        pitch_um=np.asarray(pitch),
        keys=np.asarray(keys, dtype=np.str_),
    )
    for k, (dtype, size) in parts.items():
        result[k] = (
            np.concatenate(stacks[k]).astype(dtype, copy=False)
            if stacks[k]
            else np.empty((0, *size), dtype)
        )
    return result


def _xyz_column(arr):
    if arr.null_count or arr.values.null_count:
        raise ValueError("Missing coordinate")
    return arr.flatten().to_numpy().reshape(-1, 3)


class WindowReader:
    """Index run bounds once. Search many boxes without reloading every group."""

    def __init__(self, path):
        self._source = pq.ParquetFile(Path(path))
        expected = schema()
        actual = self._source.schema_arrow
        if not expected.equals(actual, check_metadata=False) or any(
            (actual.metadata or {}).get(k) != expected.metadata[k]
            for k in (b"spanloom", b"labels")
        ):
            raise ValueError("Not a Spanloom v1 library")
        self.bounds = []
        frames = set()
        for idx in range(self._source.num_row_groups):
            t = self._source.read_row_group(
                idx,
                columns=[
                    "scroll",
                    "scan",
                    "level",
                    "pitch_um",
                    "origin_xyz",
                    "offset_xyz",
                ],
                use_threads=False,
            )
            if not t.num_rows:
                self.bounds.append((np.empty((0, 3)), np.empty((0, 3))))
                continue
            frames.update(
                zip(
                    *(t[k].to_pylist() for k in ("scroll", "scan", "level", "pitch_um"))
                )
            )
            origins = _xyz_column(t["origin_xyz"].combine_chunks()).astype(np.float64)
            runs = t["offset_xyz"].combine_chunks()
            off = runs.offsets.to_numpy()
            if runs.null_count or np.any(np.diff(off) < 2):
                raise ValueError("Incomplete run")
            raw = _xyz_column(runs.flatten())
            if not np.isfinite(raw).all():
                raise ValueError("Non-finite coordinate")
            self.bounds.append(
                (
                    np.minimum.reduceat(raw, off[:-1], axis=0) + origins,
                    np.maximum.reduceat(raw, off[:-1], axis=0) + origins,
                )
            )
        if len(frames) != 1:
            raise ValueError("Expected one scan frame")
        self.frame = frames.pop()

    def candidates(self, start_zyx, shape_zyx):
        """Return (row group, local row IDs) by intersection with the run's bounds."""
        low = _triplet(start_zyx, "start", 0)[::-1]
        high = low + _triplet(shape_zyx, "shape", 1)[::-1] - 1
        for g, (a, b) in enumerate(self.bounds):
            ids = np.flatnonzero(np.all((b >= low) & (a <= high), axis=1))
            if len(ids):
                yield g, ids

    def read(self, start_zyx, shape_zyx):
        """Use a zero-based array origin and a voxel count in Z, Y, X order."""

        def rows():
            for g, ids in self.candidates(start_zyx, shape_zyx):
                t = self._source.read_row_group(g, use_threads=False)
                yield from t.take(ids).to_pylist()

        return cut(rows(), self.frame, start_zyx, shape_zyx)

    def close(self):
        self._source.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def save(path, arrays):
    """Write a new NPZ without Python objects or implicit filename changes."""
    p = Path(path)
    if p.exists() or p.is_symlink():
        raise FileExistsError(p)
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("Object arrays are not supported")
    with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
        part = Path(tmp) / "part.npz"
        np.savez_compressed(part, **arrays)
        os.link(part, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New .npz file")
    parser.add_argument(
        "--start-zyx",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        required=True,
        help="First voxel center, in the scan level of the file",
    )
    parser.add_argument(
        "--shape-zyx",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        required=True,
        help="Voxel counts along Z, Y and X",
    )
    args = parser.parse_args()
    with WindowReader(args.source) as reader:
        box = reader.read(args.start_zyx, args.shape_zyx)
    save(args.output, box)
    print(
        json.dumps(
            dict(
                scroll=str(box["scroll"]),
                level=int(box["level"]),
                runs=len(box["keys"]),
                segments=len(box["piece"]),
                missing_widths=int(np.isnan(box["width_um"]).sum()),
            )
        )
    )


if __name__ == "__main__":
    main()
