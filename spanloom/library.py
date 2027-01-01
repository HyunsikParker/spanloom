"""Parquet format v1: a row is one connected run on a single scan."""

from __future__ import annotations

from pathlib import Path
import os
import tempfile

import numpy as np

from .mesh import _length

RELEASE = "b1761069bea4b9aa3fe8f788c8417e5dd18b7fed"


def schema():
    import pyarrow as pa

    v, d, f = pa.int32(), pa.float64(), pa.float32()
    s, L = pa.string(), pa.list_
    columns = [
        ("key", s),
        ("patch", s),
        ("scroll", s),
        ("scan", s),
        ("level", v),
        ("pitch_um", d),
        ("fiber_index", v),
        ("fiber_id", v),
        ("span", v),
        ("run", v),
        ("score", f),
        ("span_score", f),
        ("length_um", d),
        ("origin_xyz", L(v, 3)),
        ("offset_xyz", L(L(f, 3))),
        ("source_t", L(d)),
        ("face", L(v)),
        ("width_px", L(f)),
        ("width_um", L(f)),
    ]
    return pa.schema(
        columns,
        metadata={
            b"spanloom": b"1",
            b"labels": f"Qualzz20/ATLAS-30K@{RELEASE}".encode(),
            b"license": b"MIT; see accompanying notices. No CT samples.",
            b"position": b"promote origin and offset to float64 before adding. Units: voxels at level, XYZ",
            b"width": b"surface polyline across the flat normal at segment midpoint, null if unresolved",
        },
    )


def to_rows(surface, data):
    """Yield v1 runs. Preserve input order and topology, including tiny pieces."""
    meta = surface.meta
    previous = -1
    run = -1
    pitch = float(meta["voxel_um"])
    origin = np.floor(surface.xyz.reshape(-1, 3).max(axis=0)).astype(np.int32)
    # A common, integral local origin lets float32 offsets store subvoxel structure
    # far from the volume origin. Reconstruct in float64.
    for sl in data.runs():
        row = data.row[sl]
        s = data.source
        owner = int(s.owner[row[0]])
        run = run + 1 if owner == previous else 0
        previous = owner
        j, fid, k, score, quality = s.index[owner]
        a = np.vstack((data.p[sl.start], data.q[sl]))
        lengths = _length(np.diff(a, axis=0))
        t = s.local[row]
        src = np.r_[t[0] + data.interval[sl.start, 0], t + data.interval[sl, 1]]
        if np.any(np.diff(src) <= 0):
            raise ValueError("Source positions went backwards")
        if not np.isfinite(a).all():
            raise ValueError("Non-finite output")
        widths = data.width_vx[sl] * pitch
        off = (a - origin).astype(np.float32)
        # length is computed before quantization.
        yield dict(
            key=f"{meta['id']}/{j}/{k}/{run}",
            patch=meta["id"],
            scroll=meta["scroll"],
            scan=meta["scan"],
            level=meta["scan_level"],
            pitch_um=pitch,
            fiber_index=j,
            fiber_id=fid,
            span=k,
            run=run,
            score=score,
            span_score=quality,
            length_um=float(lengths.sum() * pitch),
            origin_xyz=origin.tolist(),
            offset_xyz=off.tolist(),
            source_t=src.tolist(),
            face=data.face[sl].tolist(),
            width_px=data.width_px[sl].tolist(),
            width_um=[float(w) if np.isfinite(w) else None for w in widths],
        )


def coords(row):
    """An n×3 NumPy array in the exact order of the source, in scan-level voxels."""
    return np.asarray(row["origin_xyz"], np.float64) + np.asarray(
        row["offset_xyz"], np.float64
    )


def sample(row, step_um=150.0):
    """Uniform 3D arclength samples. Include both endpoints; never cross rows."""
    if not np.isfinite(step_um) or step_um <= 0:
        raise ValueError("Spacing must be positive")
    xyz = coords(row)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ with three columns")
    dist = np.r_[0.0, np.cumsum(_length(np.diff(xyz, axis=0)) * row["pitch_um"])]
    if not np.isfinite(dist).all() or not (row["pitch_um"] > 0) or dist[-1] <= 0:
        raise ValueError("This run has no positive arclength")
    count = int(np.ceil(dist[-1] / step_um))
    if count > 1_000_000:
        raise ValueError("Too many samples per run")
    points = np.linspace(0, dist[-1], count + 1)
    return np.column_stack([np.interp(points, dist, v) for v in xyz.T])


def writer(path, items):
    """Write to a new path only; remove just the private partial on failure."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    spec = schema()
    n = 0
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "part"
        with pq.ParquetWriter(
            part,
            spec,
            compression="zstd",
            compression_level=4,
            use_dictionary=["patch", "scroll", "scan"],
        ) as save:
            buf = []
            for item in items:
                buf.append(item)
                n += 1
                if len(buf) == 256:
                    save.write_table(pa.Table.from_pylist(buf, schema=spec))
                    buf.clear()
            if buf:
                save.write_table(pa.Table.from_pylist(buf, schema=spec))
        if pq.ParquetFile(part).metadata.num_rows != n:
            raise RuntimeError("Truncated table")
        os.link(part, path)
    return n


def read_runs(path, patch=None):
    """Iterate v1 rows in file order."""
    import pyarrow.parquet as pq

    source = pq.ParquetFile(Path(path))
    spec = source.schema_arrow
    if (
        (spec.metadata or {}).get(b"spanloom") != b"1"
        or (spec.metadata or {}).get(b"labels") != schema().metadata[b"labels"]
        or not spec.equals(schema(), check_metadata=False)
    ):
        raise ValueError("Not a Spanloom v1 library")
    if patch is None:
        blocks = source.iter_batches(batch_size=128, use_threads=False)
    else:
        # Project the cheap index first; a sparse selection must not read
        # the full geometry of a scroll. Keep original row order.
        import pyarrow.compute as pc

        def selected():
            for rg in range(source.num_row_groups):
                ids = source.read_row_group(
                    rg, columns=["patch"], use_threads=False
                ).column(0)
                if not pc.any(pc.equal(ids, patch)).as_py():
                    continue
                for block in source.iter_batches(
                    row_groups=[rg], batch_size=128, use_threads=False
                ):
                    yield block.filter(pc.equal(block.column("patch"), patch))

        blocks = selected()
    for block in blocks:
        yield from block.to_pylist()
