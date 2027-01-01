"""Small surfaces with known affine maps, holes and seams."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from spanloom.lift import Surface, lift, visible
from spanloom.library import to_rows


def stripe(points=None, extra=(), *, number=20):
    if points is None:
        points = [[0.25, 1.5, 1.0], [2.25, 1.5, 1.0], [3.75, 1.5, 1.0]]
    result = dict(
        id=number,
        score=0.85,
        spans=[dict(score=0.9, points=p) for p in [points, *extra]],
        links=[],
    )
    if extra:
        result["links"] = [
            dict(points=[[0.25, 2, 1], [3.5, 1, 1]], score=None) for _ in extra
        ]
    return result


@pytest.fixture
def tile():
    def make(*, name="Example_A", specimen="Example", fibers=None):
        y, x = np.mgrid[:5, :5]
        uv = np.stack([x, y], axis=-1).astype(float)
        xyz = np.stack([100 + x * 3, 200 + y * 4, 300 + x * 4], axis=-1).astype(float)
        flags = np.full((4, 4), 3, dtype=np.uint8)
        meta = dict(
            id=name,
            scroll=specimen,
            scan="example.test/" + specimen + "/2",
            voxel_um=10.0,
            scan_level=2,
            flatten_size_px=[5, 5],
        )
        return Surface(meta, [stripe()] if fibers is None else fibers, uv, xyz, flags)

    return make


@pytest.fixture
def rows(tile):
    def make(s=None, *, widths=True):
        if s is None:
            s = tile()
        with s.chart() as c:
            r = lift(c, visible(s.fibers), widths=widths)
            return list(to_rows(s, r))

    return make


@pytest.fixture
def shard():
    def make(path, tiles):
        entries = []
        for t in tiles:
            rec = dict(
                t.meta,
                fibers=t.fibers,
                triangles=t.triangles.tolist(),
                n_fibers=len(t.fibers),
            )
            for i, k in enumerate("xyz"):
                rec[k] = t.xyz[:, :, i].tolist()
            for i, k in enumerate("uv"):
                rec[k] = (t.uv_px[:, :, i] / t.meta["flatten_size_px"][i]).tolist()
            entries.append(rec)
        pq.write_table(pa.Table.from_pylist(entries), path)
        return path

    return make
