"""Estimate added spatial support in two acquisitions. Offline; no source data in this repository."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from spanloom.gaps import GUARD, blocks, densify, report, separate, supplements
from spanloom.library import read_runs
from spanloom.pcl import make_document

ROOT = Path(__file__).resolve().parent
FRAMES = {
    "P": ("PHercParis4", "20260411134726", 2.400, 645),
    "H": ("PHerc0332", "20251211183505", 2.399, 266),
}


def check(f, rec):
    if f.is_symlink() or f.stat().st_size != rec["size"]:
        raise ValueError(f"Wrong local file: {f.name}")
    with f.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != rec["sha256"]:
            raise ValueError(f"Changed input: {f.name}")
    return f


def volume(folder, tag):
    name, rev, base_um, _ = FRAMES[tag]
    catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
    record = next(r for r in catalog["specimens"] if r["scroll"] == name)
    if record["file"] != name + ".parquet" or len(record["frames"]) != 1:
        raise ValueError("Unexpected specimen catalog")
    f = check(
        folder / record["file"], dict(size=record["bytes"], sha256=record["sha256"])
    )
    frame = record["frames"][0]
    tail = f"/{name}/volumes/{rev}-{base_um:.3f}um-0.2m-78keV-masked.zarr/2"
    if (
        not frame["scan"].endswith(tail)
        or frame["level"] != 2
        or abs(frame["pitch_um"] - 4 * base_um) > 1.0e-5
    ):
        raise ValueError(
            "Scan ID, voxel pitch or pyramid level does not match the references"
        )
    rows = list(read_runs(f))
    if any(
        row["scroll"] != name or any(row[k] != frame[k] for k in frame) for row in rows
    ):
        raise ValueError("Inconsistent row frame")
    return blocks(rows), float(frame["pitch_um"]) * 0.001


def references(folder, tag, pitch, manifest):
    """Treat even a straight connector over a flagged break as occupied by the reference."""
    name, serial, _, count = FRAMES[tag]
    files = [item for item in manifest["fibers"] if item["group"] == tag]
    if [i["ordinal"] for i in files] != list(range(count)):
        raise ValueError("Incomplete baseline")
    clouds = []
    n = 0
    for obj in files:
        file = folder / f"{tag}{obj['ordinal']:04d}.json"
        doc = json.loads(check(file, obj).read_text(encoding="utf-8"))
        if doc["type"] != "vc3d_fiber" or doc["version"] not in (3, 4):
            raise ValueError("Not a VC3D line")
        if (
            doc.get("vc_open_data_coordinate_space", f"{name}/{serial}@L0")
            != f"{name}/{serial}@L0"
        ):
            raise ValueError("Wrong coordinate space")
        if (doc.get("coordinates") or {}).get("scale_factor", 1) != 1 or doc.get(
            "vc_open_data_source_coordinate_scale_factor", 1
        ) != 1:
            raise ValueError("Input not in base voxels")
        xyz = np.asarray(doc["line_points"], dtype=float) / 4.0
        n += len(xyz)
        clouds.append(densify(xyz * pitch))
    points = np.concatenate(clouds)
    return points, dict(files=len(files), vertices=n, after_densification=len(points))


def crossings(directory, manifest):
    """Generate only the points supplied by the organizers, not surfaces between them."""
    spec = manifest["crossings"]
    for k in range(7):

        def array(key):
            rel = f"shard_{k}/{key}.npy"
            file = check(directory / rel, spec[rel])
            return np.load(file, allow_pickle=False, mmap_mode="r")

        origins = array("ray_origin_zyx")
        vectors = array("ray_step_zyx")
        values = array("crossing_t")
        level = array("crossing_level")
        off = array("crossing_offsets").astype(np.int64)
        if (
            off[0] != 0
            or off[-1] != len(values)
            or len(values) != len(level)
            or len(off) != len(origins) + 1
        ):
            raise ValueError("Unaligned model arrays")
        if (
            np.any(np.diff(off) < 0)
            or not np.isfinite(level).all()
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid crossing row")
        if (
            origins.shape != vectors.shape
            or origins.shape[1] != 3
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1.0e-4)
        ):
            raise ValueError("Invalid direction field")
        for i in range(0, len(origins), 40000):
            last = min(i + 40000, len(origins))
            idx = np.repeat(np.arange(i, last), np.diff(off[i : last + 1]))
            t = values[off[i] : off[last], None].astype(float)
            zyx = origins[idx].astype(float) + vectors[idx] * t
            if len(zyx):
                yield zyx[:, ::-1]


def distance(queries, cloud):
    """Return nearest distances up to the decision margin; infinity means farther."""
    tree = cKDTree(cloud, leafsize=24)
    d, _ = tree.query(
        queries.reshape(-1, 3), k=1, distance_upper_bound=GUARD + 0.001, workers=1
    )
    return d.reshape(queries.shape[:-1])


def model_support(folder, pitch, group, manifest):
    n = 0
    nearest = np.full(group.samples.shape[:-1], np.inf)
    # The published reference Zarr's scale 0 is the 4x-downsampled scan.
    # The crossing arrays are ZYX in that frame, not full-resolution L0.
    for xyz in crossings(folder, manifest):
        n += len(xyz)
        nearest = np.minimum(nearest, distance(group.samples, xyz * pitch))
    if n != 22706484:
        raise ValueError("Unexpected number of public crossings")
    z = group.samples[:, :, 2] / pitch
    in_slab = ((z >= 7500) & (z < 17500)).all(axis=1)
    return nearest, in_slab, n


def measure(library, lines, rays, manifest, tag):
    group, pitch = volume(library, tag)
    ref, info = references(lines, tag, pitch, manifest)
    d = distance(group.samples, ref)
    far = separate(d)
    keep = far.copy()
    info["samples"] = int(group.samples.shape[0] * group.samples.shape[1])
    info["within_100um"] = int((d <= 0.1).sum())
    stats = dict(
        reference=info,
        all=report(group, np.ones(len(group), bool)),
        clear_of_lines=report(group, far),
    )
    if tag == "P":
        m, inside, count = model_support(rays, pitch, group, manifest)
        clear = separate(m)
        keep &= clear
        stats["model"] = dict(
            crossings=count,
            inside=report(group, inside),
            within_100um_inside=int((m[inside] <= 0.1).sum()),
            clear_of_crossings_inside=report(group, inside & clear),
            clear_of_both_inside=report(group, inside & keep),
        )
    stats["clear"] = report(group, keep)
    items = supplements(group, keep)
    stats["selections"] = len(items)
    stats["selection_length_mm"] = sum(r["length_um"] for r in items) * 0.001
    points = make_document(items, min_um=0.0) if items else None
    stats["points"] = (
        sum(len(g["points"]) for g in points["collections"].values()) if points else 0
    )
    return stats, points


def run(library, lines, rays, manifest, out, write_points=False):
    out.mkdir()
    metrics = {}
    for tag, (name, *_) in FRAMES.items():
        stats, doc = measure(library, lines, rays, manifest, tag)
        metrics[name] = stats
        if write_points and doc:
            with (out / (name + ".json")).open("x", encoding="utf-8") as f:
                json.dump(doc, f, separators=(",", ":"), allow_nan=False)
        print(name, stats["selections"], "suggested collections", flush=True)
    (out / "support.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument(
        "lines",
        type=Path,
        help="Private folder with P0000.json … P0644.json and H0000.json … H0265.json",
    )
    p.add_argument("rays", type=Path, help="PHercParis4 winding_inference folder")
    p.add_argument("out", type=Path, help="New directory for the results")
    p.add_argument(
        "--write-points",
        action="store_true",
        help="Also write private, unbound point collections",
    )
    args = p.parse_args()
    manifest = json.loads((ROOT / "references.json").read_text(encoding="utf-8"))
    run(args.library, args.lines, args.rays, manifest, args.out, args.write_points)
