"""Check serialized traces against source triangles without using the C++ kernel."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import shapely

from spanloom.library import coords
from spanloom.lift import surfaces


ROOT = Path(__file__).resolve().parent.parent


def verify(f, record):
    if f.parent != f.resolve().parent or f.is_symlink():
        raise ValueError("Unexpected path")
    with f.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {f.name}")


def samples(source, picks):
    """Read just the selected source rows in the specified order per shard."""
    index = {
        r["name"]: r
        for r in json.loads((ROOT / "surfaces.json").read_text(encoding="utf-8"))
    }
    requests = defaultdict(dict)
    for scroll, group in picks.items():
        for r in group:
            requests[r["source"]][r["row"]] = (scroll, r["id"])
    for name, rows in sorted(requests.items()):
        path = source.resolve() / name
        verify(path, index[name])
        pf = pq.ParquetFile(path)
        cursor = 0
        for gi in range(pf.num_row_groups):
            n = pf.metadata.row_group(gi).num_rows
            ask = [k for k in sorted(rows) if cursor <= k < cursor + n]
            if ask:
                table = pf.read_row_group(gi, use_threads=False)
                for k in ask:
                    sink = pa.BufferOutputStream()
                    pq.write_table(table.slice(k - cursor, 1), sink, compression=None)
                    s = next(surfaces(pa.BufferReader(sink.getvalue())))
                    if (s.meta["scroll"], s.meta["id"]) != rows[k]:
                        raise ValueError("Wrong patch")
                    yield s
            cursor += n
        if any(j < 0 or j >= cursor for j in rows):
            raise IndexError(name)


def selected(folder, picks):
    """Read each geometry group at most once."""
    result = defaultdict(list)
    directory = folder.resolve()
    doc = json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
    for item in doc["specimens"]:
        if item["scroll"] not in picks:
            continue
        path = directory / item["file"]
        if path.parent != directory:
            raise ValueError("Unexpected catalog path")
        verify(path, item)
        keys = pa.array([p["id"] for p in picks[item["scroll"]]], type=pa.string())
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            names = pf.read_row_group(g, columns=["patch"], use_threads=False).column(0)
            mask = pc.is_in(names, value_set=keys)
            if pc.any(mask).as_py():
                subset = pf.read_row_group(g, use_threads=False).filter(mask)
                for row in subset.to_pylist():
                    result[row["patch"]].append(row)
    return result


def solve_xy(tri, xyz, xy):
    """Each face supplies an independent affine map from pixel to volume."""
    a = np.ones((*tri.shape[:2], 3))
    a[:, :, :2] = tri
    b = np.ones((*xy.shape[:2], 3))
    b[:, :, :2] = xy
    weights = np.linalg.solve(a.transpose(0, 2, 1), b.transpose(0, 2, 1)).transpose(
        0, 2, 1
    )
    if np.min(weights) < -1e-6:
        raise ValueError("Invalid triangle address")
    return weights @ xyz


def even(values, n):
    a = list(values)
    return [a[i] for i in np.linspace(0, len(a) - 1, min(len(a), n), dtype=int)]


@dataclass
class Probe:
    key: str
    edge: int
    uv: np.ndarray
    fraction: np.ndarray
    path: np.ndarray


class Reference:
    """Enumerate each enabled triangle directly from the release documentation."""

    def __init__(self, s):
        self.patch = s.meta["id"]
        self.xy = s.uv_px.reshape(-1, 2)
        self.xyz = s.xyz.reshape(-1, 3)
        self.pitch = s.meta["voxel_um"]
        self.s = s
        flags = s.triangles
        y, x = np.indices(flags.shape)
        a = y * s.xyz.shape[1] + x
        b = a + 1
        c = a + s.xyz.shape[1]
        d = c + 1
        ids = np.stack(
            (np.stack((a, c, b), axis=2), np.stack((b, c, d), axis=2)), axis=2
        )
        self.ids = ids.reshape(-1, 3)
        self.on = np.stack((flags & 1, flags & 2), axis=2).ravel() != 0
        self.active = self.ids[self.on]
        self.uv = self.xy[self.active]
        self.lo = self.uv.min(axis=1)
        self.hi = self.uv.max(axis=1)
        self.nodes = np.unique(self.active.ravel())
        self.tree = cKDTree(self.xy[self.nodes])

    def candidates(self, lo, hi):
        return np.flatnonzero(
            ((self.hi >= lo - 1.0e-9) & (self.lo <= hi + 1.0e-9)).all(axis=1)
        )

    def at(self, p):
        answers = []
        for f in self.candidates(p, p):
            a = np.vstack((self.uv[f].T, np.ones(3)))
            if abs(np.linalg.det(a)) < 1e-10:
                continue
            bary = np.linalg.solve(a, np.r_[p, 1.0])
            if np.min(bary) >= -1.0e-9:
                answers.append(bary @ self.xyz[self.active[f]])
        if not answers:
            raise ArithmeticError("No independent hit")
        if np.max(np.linalg.norm(answers - answers[0], axis=1)) > 1e-5:
            raise ArithmeticError("Conflicting midpoint")
        return answers[0]

    def compare(self, p):
        mid = p.uv.mean(axis=0)
        a = self.at(p.uv[0])
        b = self.at(p.uv[1])
        target = self.at(mid)
        nearest = self.xyz[self.nodes[self.tree.query(mid)[1]]]
        stored = np.array([np.interp(0.5, p.fraction, v) for v in p.path.T])
        err = [
            float(np.linalg.norm(target - est))
            for est in (nearest, (a + b) / 2, stored)
        ]
        return dict(
            key=p.key, edge=p.edge, nearest=err[0], chord=err[1], library=err[2]
        )

    def bar(self, uv, t, w, physical):
        # GEOS clips a fresh line against every candidate polygon. The
        # production code's bins, barycentric clipper and join logic are absent.
        mid = (1 - t) * uv[0] + t * uv[1]
        dx, dy = uv[1] - uv[0]
        half = np.array([-dy, dx]) * w / (2 * math.hypot(dx, dy))
        start, end = mid - half, mid + half
        hits = self.candidates(np.minimum(start, end), np.maximum(start, end))
        line = shapely.LineString([start, end])
        geom = shapely.intersection(shapely.polygons(self.uv[hits]), line)
        good = shapely.length(geom) > 1.0e-11
        if not np.any(good):
            raise ArithmeticError("Missing transverse probe")
        clips = geom[good]
        base = self.active[hits[good]]
        uv_piece, which = shapely.get_coordinates(clips, return_index=True)
        if not np.array_equal(which, np.repeat(np.arange(len(base)), 2)):
            raise ValueError("Nonlinear intersection")
        pts = solve_xy(self.xy[base], self.xyz[base], uv_piece.reshape(-1, 2, 2))
        length = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1).sum()
        residual = float(abs(shapely.length(clips).sum() - w))
        return dict(
            reference_um=float(length * self.pitch),
            nominal_abs_um=float(abs(length - w) * self.pitch),
            stored_abs_um=float(abs(length * self.pitch - physical)),
            unaccounted_px=residual,
        )

    def inspect(self, rows):
        probes = []
        bars = []
        max_error = 0.0
        arc_error = 0.0
        max_width = 0.0
        total = 0
        last = {}
        for row in rows:
            j, k = row["fiber_index"], row["span"]
            key = row["key"]
            if (
                key != f"{self.patch}/{j}/{k}/{row['run']}"
                or row["pitch_um"] != self.pitch
            ):
                raise ValueError("Run identity or scale changed")
            fiber = self.s.fibers[j]
            if fiber["id"] != row["fiber_id"]:
                raise ValueError("Fiber ID changed")
            seq = np.asarray(fiber["spans"][k]["points"])
            t = np.asarray(row["source_t"])
            xyz = coords(row)
            f = np.asarray(row["face"])
            if (
                len(t) != len(xyz)
                or len(t) != len(f) + 1
                or not len(f)
                or not np.all(np.diff(t) > 0)
            ):
                raise ValueError("Nonmonotone or truncated polyline")
            if t[0] < last.get((j, k), 0) or t[-1] > len(seq) - 1:
                raise ValueError("Overlapping runs or outside the observed span")
            last[j, k] = t[-1]
            if len(row["width_um"]) != len(f) or len(row["width_px"]) != len(f):
                raise ValueError("Wrong number of width readings")
            if f.min() < 0 or not self.on[f].all():
                raise ValueError("Disabled face")
            v = self.ids[f]
            if not (v[:-1, :, None] == v[1:, None, :]).any(axis=(1, 2)).all():
                raise ValueError("Two consecutive segments have no shared vertex")
            mid = (t[1:] + t[:-1]) / 2
            local = np.floor(mid).astype(int)
            u = np.column_stack((t[:-1] - local, t[1:] - local))
            if np.min(u) < -1e-10 or np.max(u) > 1 + 1.0e-10:
                raise ValueError("A piece crosses a source corner")
            knots = seq[local, None] + u[:, :, None] * (
                seq[local + 1, None] - seq[local, None]
            )
            reference = solve_xy(self.xy[v], self.xyz[v], knots[:, :, :2])
            typed = np.stack((xyz[:-1], xyz[1:]), axis=1)
            err = np.linalg.norm(typed - reference, axis=2)
            if not np.isfinite(err).all():
                raise ValueError("Invalid coordinate")
            max_error = max(max_error, float(err.max()))
            total += len(f)
            el = float(np.linalg.norm(xyz[1:] - xyz[:-1], axis=1).sum() * self.pitch)
            arc_error = max(arc_error, abs(el - row["length_um"]))
            width = knots[:, :, 2].mean(axis=1)
            max_width = max(max_width, float(np.max(np.abs(width - row["width_px"]))))
            for pos, w in enumerate(row["width_um"]):
                if w is not None:
                    m = local[pos]
                    bars.append((seq[m : m + 2, :2], mid[pos] - m, width[pos], w))
            cuts = np.r_[0, np.flatnonzero(np.diff(local)) + 1, len(f)]
            for first, stop in zip(cuts, cuts[1:]):
                m = int(local[first])
                if t[first] == m and t[stop] == m + 1:
                    probes.append(
                        Probe(
                            key,
                            m,
                            seq[m : m + 2, :2],
                            t[first : stop + 1] - m,
                            xyz[first : stop + 1],
                        )
                    )
        midpoint = [self.compare(probe) for probe in even(probes, 32)]
        checks = [self.bar(*probe) for probe in even(bars, 6)]
        return dict(
            id=self.patch,
            scroll=self.s.meta["scroll"],
            pitch_um=self.pitch,
            runs=len(rows),
            pieces=total,
            eligible_edges=len(probes),
            max_error_vx=max_error,
            max_arc_um=arc_error,
            max_nominal_px=max_width,
            centers=midpoint,
            bars=checks,
        )


def aggregate(checks):
    centers = [c for p in checks for c in p["centers"]]
    widths = [b for p in checks for b in p["bars"]]
    score = dict(
        patches=len(checks),
        specimens=len({p["scroll"] for p in checks}),
        pieces=sum(p["pieces"] for p in checks),
        centers=len(centers),
        bars=len(widths),
        runs=sum(p["runs"] for p in checks),
        eligible=sum(p["eligible_edges"] for p in checks),
    )
    for name in ("max_error_vx", "max_arc_um", "max_nominal_px"):
        score[name] = max(p[name] for p in checks)
    for name in ("nearest", "chord", "library"):
        e = np.array([p[name] for p in centers])
        score[name + "_rms_vx"] = float(np.sqrt(np.mean(e**2)))
        score[name + "_max_vx"] = float(e.max())
    score["chord_gain"] = score["chord_rms_vx"] - score["library_rms_vx"]
    score["nearest_gain"] = score["nearest_rms_vx"] - score["library_rms_vx"]
    for name in ("nominal_abs_um", "stored_abs_um", "unaccounted_px"):
        e = np.array([p[name] for p in widths])
        score[name + "_max"] = float(e.max())
        score[name + "_mean"] = float(e.mean())
    return score


def replay(source, library, picks):
    rows = selected(library, picks)
    want = {x["id"] for group in picks.values() for x in group}
    measures = []
    for s in samples(source, picks):
        key = s.meta["id"]
        want.remove(key)
        measures.append(Reference(s).inspect(rows.get(key, [])))
        if len(measures) % 36 == 0:
            print(f"Verified {len(measures)} patches", flush=True)
    if want:
        raise ValueError("Incomplete holdout")
    by_scroll = {
        k: aggregate([p for p in measures if p["scroll"] == k]) for k in sorted(picks)
    }
    all_scores = aggregate(measures)
    all_scores["wins"] = sum(
        int(v["chord_gain"] > 0 and v["nearest_gain"] > 0) for v in by_scroll.values()
    )
    return dict(total=all_scores, by_scroll=by_scroll, patches=measures)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surfaces", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    selection = json.loads(
        Path(__file__).with_name("panels.json").read_text(encoding="utf-8")
    )
    report = replay(args.surfaces, args.library, selection)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["total"], indent=2, allow_nan=False))
