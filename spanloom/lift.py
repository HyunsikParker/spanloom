"""Read public surface labels and lift only observed parts of their centerlines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mesh import Chart, _length


@dataclass
class Surface:
    meta: dict
    fibers: list
    uv_px: np.ndarray
    xyz: np.ndarray
    triangles: np.ndarray

    def chart(self):
        return Chart(self.uv_px, self.xyz, self.triangles, self.meta["flatten_size_px"])


def surfaces(path: Path, batch=8):
    """Stream an ATLAS-30K surface shard. No CT or paired-surface table is read."""
    import pyarrow.parquet as pq

    names = [
        "id",
        "scroll",
        "scan",
        "scan_level",
        "voxel_um",
        "flatten_size_px",
        "n_fibers",
    ]
    grid = ["x", "y", "z", "u", "v", "triangles"]
    source = pq.ParquetFile(path)
    for block in source.iter_batches(
        columns=names + ["fibers"] + grid, batch_size=batch, use_threads=False
    ):
        cols = dict(zip(block.column_names, block.columns))
        for i in range(block.num_rows):
            meta = {k: cols[k][i].as_py() for k in names}
            if not (0 < meta["voxel_um"] < 1e4):
                raise ValueError("Invalid pitch")

            def dense(k):
                arr = cols[k][i].values
                if arr.null_count:
                    raise ValueError("Null row")
                widths = arr.value_lengths().to_numpy()
                if len(widths) < 1 or not (widths == widths[0]).all():
                    raise ValueError("Ragged surface")
                return arr.flatten().to_numpy().reshape(len(arr), int(widths[0]))

            uv = np.stack([dense(a) for a in "uv"], axis=-1).astype(np.float64)
            uv *= np.asarray(meta["flatten_size_px"], np.float64)
            xyz = np.stack([dense(a) for a in "xyz"], axis=-1).astype(np.float64)
            fibers = cols["fibers"][i].as_py()
            if len(fibers) != meta["n_fibers"]:
                raise ValueError("Trace count does not match metadata")
            yield Surface(meta, fibers, uv, xyz, dense("triangles"))


@dataclass
class SegmentSet:
    rays: np.ndarray
    widths: np.ndarray
    owner: np.ndarray
    local: np.ndarray
    index: list
    point_count: int
    links: int
    skipped: int

    def source(self, row):
        return self.index[self.owner[row]]


def visible(fibers):
    rays, widths, owners, locals_, index = [], [], [], [], []
    points = links = skipped = 0
    for j, fiber in enumerate(fibers):
        links += len(fiber["links"] or [])
        for k, span in enumerate(fiber["spans"]):
            info = (j, fiber["id"], k, fiber["score"], span["score"])
            seq = np.asarray(span["points"], np.float64)
            points += len(seq)
            if len(seq) < 2:
                index.append(info)
                skipped += 1
                continue
            if seq.ndim != 2 or seq.shape[1] != 3 or not np.isfinite(seq).all():
                raise ValueError("Missing trace coordinate")
            # Keep original indices. Repeated knots contribute no length and
            # force a new run: no manufactured link is ever inserted.
            good = np.flatnonzero((np.diff(seq[:, :2], axis=0) != 0).any(axis=1))
            owners.extend([len(index)] * len(good))
            locals_.extend(good)
            rays.append(np.column_stack((seq[good, :2], seq[good + 1, :2])))
            widths.append(np.column_stack((seq[good, 2], seq[good + 1, 2])))
            index.append(info)
            skipped += int(len(good) == 0)
    return SegmentSet(
        np.concatenate(rays) if rays else np.empty((0, 4)),
        np.concatenate(widths) if widths else np.empty((0, 2)),
        np.asarray(owners, dtype=np.int64),
        np.asarray(locals_, dtype=np.int64),
        index,
        points,
        links,
        skipped,
    )


@dataclass
class Lift:
    source: SegmentSet
    row: np.ndarray
    face: np.ndarray
    interval: np.ndarray
    p: np.ndarray
    q: np.ndarray
    join: np.ndarray
    width_px: np.ndarray
    width_vx: np.ndarray
    table: np.ndarray

    def runs(self):
        starts = np.flatnonzero(~self.join)
        for start, stop in zip(starts, [*starts[1:], len(self.row)]):
            yield slice(int(start), int(stop))

    def metrics(self):
        uv = _length(self.source.rays[:, 2:] - self.source.rays[:, :2])
        t = self.table
        src = t[:, 0].astype(np.int64)
        ds = uv[src] * (t[:, 3] - t[:, 2])
        lo = t[:, 1]
        intervals = ds[lo >= 0]
        seen = np.unique(self.source.owner[self.row])
        out = dict(
            fibers_present=len({self.source.index[i][0] for i in seen}),
            spans=len(self.source.index),
            spans_present=len(seen),
            links=self.source.links,
            runs=int((~self.join).sum()),
            pieces=len(self.row),
            points=self.source.point_count,
            empty_spans=self.source.skipped,
            total_px=float(uv.sum()),
            covered_px=float(intervals.sum()),
            void_px=float(ds[lo == -1].sum()),
            overlap_px=float(ds[lo == -2].sum()),
            width_px=float(intervals[np.isfinite(self.width_vx)].sum()),
            arc_vx=float(_length(self.q - self.p).sum()),
        )
        return out


def lift(chart, s, *, widths=True):
    """Split at missing and ambiguous faces, path breaks and disconnected seams."""
    row, f, lr, p, q, join, table = chart.cut(s.rays)
    j = s.owner[row]
    k = s.local[row]
    join[1:] &= (j[1:] == j[:-1]) & (
        ((k[1:] == k[:-1]) & (row[1:] == row[:-1]))
        | ((k[1:] == k[:-1] + 1) & (row[1:] == row[:-1] + 1))
    )
    mid = lr.mean(axis=1)
    w0, w1 = s.widths[row].T
    nominal = w0 + (w1 - w0) * mid
    arc = np.full(len(row), np.nan)
    good = (nominal > 0) & (nominal < 1e4)
    if widths and good.any():
        ray = s.rays[row[good]]
        d = ray[:, 2:] - ray[:, :2]
        m = ray[:, :2] + d * mid[good, None]
        arm = (
            np.column_stack((-d[:, 1], d[:, 0]))
            * (nominal[good] / (2 * _length(d)))[:, None]
        )
        arc[good] = chart.physical_widths(np.column_stack((m - arm, m + arm)))
    return Lift(s, row, f, lr, p, q, join, nominal, arc, table)
