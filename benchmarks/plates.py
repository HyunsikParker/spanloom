"""Rebuild the interactive figures from the verified release, not from CT images."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from benchmarks import roundtrip as rt
from spanloom.library import coords


def choose(full):
    """Lower median by RMS of the chord baseline in each fixed ten-panel cohort."""
    samples = {}
    for p in full["patches"]:
        corners = p["centers"]
        if not corners:
            continue
        rms = math.sqrt(sum(c["chord"] ** 2 for c in corners) / len(corners))
        samples.setdefault(p["scroll"], []).append((rms, p["id"], corners))
    panels = {}
    choices = {}
    for name, rows in samples.items():
        value, key, corners = sorted(rows)[(len(rows) - 1) // 2]
        ordered = sorted(corners, key=lambda c: (c["chord"], c["key"], c["edge"]))
        if len(ordered) < 4:
            raise ValueError("Insufficient comparisons")
        choice = [ordered[(j * (len(ordered) - 1)) // 4] for j in (1, 2, 3)]
        panels[name] = key
        choices[key] = dict(steps=choice, chord_rms=value, n=len(corners))
    return panels, choices


def affine_basis(s):
    """Fit a local, right-handed physical frame oriented along the flat chart axes."""
    g = s.triangles
    use = np.zeros(s.xyz.shape[:2], dtype=bool)
    use[:-1, :-1] |= (g & 1) != 0
    use[1:, 1:] |= (g & 2) != 0
    use[1:, :-1] |= g != 0
    use[:-1, 1:] |= g != 0
    xy = s.uv_px[use]
    xyz = s.xyz[use]
    center = xyz.mean(axis=0)
    m = np.linalg.lstsq(xy - xy.mean(axis=0), xyz - center, rcond=None)[0]
    x = m[0] / np.linalg.norm(m[0])
    z = np.cross(x, m[1])
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    rot = np.stack([x, y, z], axis=1)
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1.0e-9):
        raise ArithmeticError()
    return center, rot


def simplification(a, tol):
    """Reduce the visual mesh only. Keep original vertices in both frames."""
    keep = np.zeros(len(a), bool)
    keep[0] = True
    keep[-1] = True
    work = [(0, len(a) - 1)]
    while work:
        left, right = work.pop()
        if right - left < 2:
            continue
        d = a[right] - a[left]
        v = a[left + 1 : right] - a[left]
        t = np.clip((v @ d) / max(1.0e-15, d @ d), 0, 1)
        r = v - t[:, None] * d
        delta = np.einsum("ij,ij->i", r, r)
        p = delta.argmax()
        if delta[p] > tol * tol:
            k = p + left + 1
            keep[k] = True
            work.extend([(left, k), (k, right)])
    return a[keep]


def net(s):
    w, h = s.meta["flatten_size_px"]
    delta = max(w, h) / 50
    queries = np.array(
        [[0, y, w, y] for y in np.arange(delta / 2, h, delta)]
        + [[x, 0, x, h] for x in np.arange(delta / 2, w, delta)],
        float,
    )
    with s.chart() as c:
        ids, _, u, p, q, joined, _ = c.cut(queries)
    joined[1:] &= ids[1:] == ids[:-1]
    starts = np.flatnonzero(~joined)
    for a, b in zip(starts, [*starts[1:], len(ids)]):
        r = queries[ids[a]]
        t = np.r_[u[a, 0], u[a:b, 1]]
        uv = r[:2] + (r[2:] - r[:2]) * t[:, None]
        xyz = np.vstack((p[a], q[a:b]))
        yield simplification(np.c_[uv, xyz], 0.55)


def points(s, row):
    seq = s.fibers[row["fiber_index"]]["spans"][row["span"]]["points"]
    src = np.asarray(seq)[:, :2]
    t = np.asarray(row["source_t"])
    uv = np.column_stack([np.interp(t, np.arange(len(src)), col) for col in src.T])
    return np.c_[uv, coords(row)]


def diagnostic(s, ref, example, row):
    j = example["edge"]
    seq = s.fibers[row["fiber_index"]]["spans"][row["span"]]["points"]
    uv = np.array(seq)[j : j + 2, :2]
    t = np.array(row["source_t"])
    idx = np.flatnonzero((t >= j) & (t <= j + 1))
    if t[idx[0]] != j or t[idx[-1]] != j + 1:
        raise ValueError("Not a full edge")
    faces = np.asarray(row["face"])[idx[:-1]]
    v = ref.ids[faces]
    f = t[idx] - j
    chart = uv[0] + (uv[1] - uv[0]) * f[:, None]
    endpoint_pairs = np.stack((chart[:-1], chart[1:]), axis=1)
    observed = rt.solve_xy(ref.xy[v], ref.xyz[v], endpoint_pairs)
    path = np.vstack((observed[0, 0], observed[:, 1]))
    position = np.linspace(0, 1, 101)
    curve = np.stack([np.interp(position, f, x) for x in path.T], axis=1)
    chord = path[0] + (path[-1] - path[0]) * position[:, None]
    pitch = float(s.meta["voxel_um"])
    dist = np.linalg.norm(curve - chord, axis=1) * pitch
    err = float(abs(dist[50] - example["chord"] * pitch))
    if err > 1.0e-6:
        raise ValueError("Midpoint disagrees with independent solve")
    mark = np.column_stack((chart, path))
    return (
        mark,
        dict(
            key=row["key"],
            edge=j,
            faces=len(faces),
            miss_um=round(float(dist[50]), 7),
            line_um=round(float(np.linalg.norm(path[-1] - path[0]) * pitch), 3),
            profile=np.round(dist, 6).tolist(),
        ),
        err,
    )


def make(s, selection, rows):
    center, rot = affine_basis(s)

    def pack(a):
        local = np.column_stack((a[:, :2], (a[:, 2:] - center) @ rot))
        if not np.isfinite(local).all():
            raise ValueError("Invalid drawing")
        return np.rint(local * 100).astype(int).ravel().tolist()

    ref = rt.Reference(s)
    examples = []
    maxerr = 0.0
    lookup = {r["key"]: r for r in rows}
    for step in selection["steps"]:
        mark, d, err = diagnostic(s, ref, step, lookup[step["key"]])
        examples.append(dict(d, mark=pack(mark)))
        maxerr = max(err, maxerr)
    plate = dict(
        scroll=s.meta["scroll"],
        patch=s.meta["id"],
        pitch_um=round(float(s.meta["voxel_um"]), 6),
        count=selection["n"],
        panel_chord_rms=selection["chord_rms"],
        mesh=[pack(q) for q in net(s)],
        lines=[dict(key=row["key"], path=pack(points(s, row))) for row in rows],
        examples=examples,
    )
    return plate, maxerr


def draw(source, library, bench, picks, out):
    panels, choices = choose(bench)
    selected = {k: [t for t in picks[k] if t["id"] == s] for k, s in panels.items()}
    records = rt.selected(library, selected)
    out.mkdir()
    figures = []
    for s in rt.samples(source, selected):
        k = s.meta["id"]
        name = s.meta["scroll"]
        if not re.fullmatch("[a-zA-Z0-9_.-]+", name):
            raise ValueError("Unexpected specimen")
        record, error = make(s, choices[k], records[k])
        f = out / (name + ".js")
        payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
        if "<" in payload:
            raise ValueError("Unexpected string")
        f.write_text(
            "window.SpanloomPlates[" + json.dumps(name) + "]=" + payload + ";\n",
            encoding="utf-8",
        )
        figures.append(
            dict(
                key=k,
                name=name,
                grid=len(record["mesh"]),
                lines=len(records[k]),
                bytes=f.stat().st_size,
                max_midpoint_error_um=error,
                examples=len(record["examples"]),
            )
        )
    return figures


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("surfaces", type=Path)
    ap.add_argument("library", type=Path)
    ap.add_argument(
        "full_report", type=Path, help="Detailed JSON from benchmarks.roundtrip"
    )
    ap.add_argument(
        "output", type=Path, help="New directory for the browser plate files"
    )
    args = ap.parse_args()
    full = json.loads(args.full_report.read_text(encoding="utf-8"))
    picks = json.loads(
        Path(__file__).with_name("panels.json").read_text(encoding="utf-8")
    )
    docs = draw(args.surfaces, args.library, full, picks, args.output)
    print(len(docs), "plates")
