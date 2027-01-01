"""Select half-millimeter arcs outside a reference neighborhood. No inference or joining."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np

from .library import coords

WINDOW = 0.5  # millimeters
SEPARATION = 0.5
PROBES = 11
DENSE_STEP = 0.02
# If every curve sample clears this radius, every point on the tested
# arc clears SEPARATION, including the interiors of linear reference edges.
GUARD = SEPARATION + 0.5 * (WINDOW / (PROBES - 1) + DENSE_STEP)


def length_parameter(path):
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or not len(p):
        raise ValueError("Expected a finite XYZ line")
    return np.r_[0.0, np.cumsum(np.linalg.norm(p[1:] - p[:-1], axis=1))]


def at(path, d, t):
    return np.stack([np.interp(t, d, column) for column in path.T], axis=-1)


def densify(path):
    """Keep every stored reference point and fill long chords conservatively."""
    d = length_parameter(path)
    keep = np.diff(d) > DENSE_STEP
    if not keep.any():
        return path
    lo = np.flatnonzero(keep)
    delta = np.diff(d)[lo]
    count = np.ceil(delta / DENSE_STEP).astype(np.int64) - 1
    n = int(count.sum())
    if n > 5_000_000:
        raise ValueError("Suspicious reference extent")
    j = np.repeat(lo, count)
    k = (np.arange(n) - np.repeat(np.cumsum(count) - count, count) + 1) / np.repeat(
        count + 1, count
    )
    add = path[j] * (1 - k[:, None]) + path[j + 1] * k[:, None]
    return np.vstack((path, add))


@dataclass
class Windows:
    paths: list
    owner: np.ndarray
    start: np.ndarray
    samples: np.ndarray

    def __len__(self):
        return len(self.start)


def blocks(rows):
    """Center a grid of disjoint test windows in each run; discard the remainder."""
    lines = []
    owner = []
    low = []
    samples = []
    for row in rows:
        path = coords(row)
        pitch = row["pitch_um"] * 0.001
        if not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("Invalid scan pitch")
        d = length_parameter(path) * pitch
        n = int(d[-1] // WINDOW)
        if not n:
            continue
        if n > 100000:
            raise ValueError("Suspicious run length")
        start = (d[-1] - n * WINDOW) / 2 + np.arange(n) * WINDOW
        grid = start[:, None] + np.linspace(0, WINDOW, PROBES)
        samples.append(at(path, d, grid) * pitch)
        owner.extend([len(lines)] * n)
        low.extend(start)
        lines.append((row, path, d))
    return Windows(
        lines,
        np.asarray(owner, int),
        np.asarray(low, float),
        np.concatenate(samples) if samples else np.empty((0, PROBES, 3)),
    )


def distinct_cells(points):
    """Number of distinct 1 mm boxes touched by the given points at eight grid origins."""
    out = []
    for delta in itertools.product([0.0, 0.5], repeat=3):
        ids = np.floor(points + np.array(delta)).astype(np.int64)
        out.append(len(np.unique(ids, axis=0)))
    return dict(min=min(out), max=max(out), at_origin=out[0])


def separate(distances):
    """Pass only if all eleven queries have a strict clearance margin."""
    a = np.asarray(distances)
    if a.ndim != 2 or a.shape[1] != PROBES or np.isnan(a).any() or (a < 0).any():
        raise ValueError("Invalid reference distances")
    return (a > GUARD + 1.0e-9).all(axis=1)


def _proposals(windows, keep):
    """Maximal passing subarcs. Boundaries are at exact distances in the original curve."""
    use = np.flatnonzero(keep)
    if not len(use):
        return
    cuts = np.flatnonzero((np.diff(use) != 1) | (np.diff(windows.owner[use]) != 0)) + 1
    for run in np.split(use, cuts):
        r = int(windows.owner[run[0]])
        base = int(np.searchsorted(windows.owner, r))
        first, stop = int(run[0] - base), int(run[-1] - base + 1)
        a, b = windows.start[run[0]], windows.start[run[-1]] + WINDOW
        row, p, d = windows.paths[r]
        end = at(p, d, np.array([a, b]))
        path = np.vstack((end[0], p[(d > a) & (d < b)], end[1]))
        if not np.isclose(
            length_parameter(path)[-1] * row["pitch_um"] * 0.001,
            b - a,
            atol=1.0e-8,
            rtol=1.0e-8,
        ):
            raise ArithmeticError("Changed the source arclength")
        key = f"{row['key']}@{first}:{stop}"
        middle = at(p, d, (a + b) / 2) * row["pitch_um"] * 0.001
        center = tuple(np.floor(middle).astype(int))
        item = dict(
            key=key,
            scroll=row["scroll"],
            scan=row["scan"],
            level=row["level"],
            pitch_um=row["pitch_um"],
            origin_xyz=row["origin_xyz"],
            offset_xyz=path - np.asarray(row["origin_xyz"]),
            length_um=(stop - first) * WINDOW * 1000.0,
        )
        yield center, item


def supplements(windows, keep):
    """Keep one longest contiguous proposal per center cube. Break ties by source key."""
    keep = np.asarray(keep)
    if keep.shape != (len(windows),) or keep.dtype.kind != "b":
        raise ValueError("Expected one boolean for each window")
    best = {}
    for cell, record in _proposals(windows, keep):
        rank = (-record["length_um"], record["key"])
        if cell not in best or rank < best[cell][0]:
            best[cell] = rank, record
    return [best[key][1] for key in sorted(best)]


def report(windows, keep):
    """Count support; a window is a piece of a label, not a distinct physical fiber."""
    ids = np.unique(windows.owner[keep])
    patches = {windows.paths[j][0]["patch"] for j in ids}
    selected = windows.samples[keep, PROBES // 2]
    return dict(
        windows=int(np.count_nonzero(keep)),
        runs=len(ids),
        patches=len(patches),
        center_cells=distinct_cells(selected),
    )
