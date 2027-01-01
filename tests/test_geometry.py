"""Geometry tests. A unit horizontal pixel is five voxels, a vertical one four."""

import numpy as np
import pytest
from conftest import stripe

from spanloom.lift import lift, visible
from spanloom.library import coords
from spanloom.mesh import Chart


def test_affine_width(tile):
    s = tile()
    with s.chart() as c:
        r = lift(c, visible(s.fibers))
        d = r.metrics()
        assert d["total_px"] == pytest.approx(3.5)
        assert d["covered_px"] == pytest.approx(d["total_px"])
        assert d["arc_vx"] == pytest.approx(17.5)
        assert d["width_px"] == pytest.approx(d["total_px"])
        np.testing.assert_allclose(r.width_vx, 4)
        assert d["runs"] == 1 and d["pieces"] > 3
        assert set(r.face % 2) == {0, 1}


def test_nonplanar_corner(tile, rows):
    s = tile(fibers=[stripe([[0.1, 0.1, 0.05], [0.9, 0.9, 0.05]])])
    s.xyz[:2, :2, 2] = 10.0
    s.xyz[1, 1, 2] = 12.0
    t = rows(s)[0]
    assert t["face"] == [0, 1]
    np.testing.assert_allclose(t["source_t"], [0, 0.5, 1])
    p = coords(t)
    assert t["length_um"] > 10 * np.linalg.norm(p[2] - p[0])
    assert p[1, 2] == pytest.approx(10.0, abs=1e-4)


def test_missing_cell_and_gap(tile, rows):
    s = tile()
    s.triangles[:, 1] = 0
    with s.chart() as c:
        r = lift(c, visible(s.fibers))
        d = r.metrics()
        assert d["void_px"] == pytest.approx(1)
        assert d["covered_px"] == pytest.approx(2.5)
        assert d["runs"] == 2
    a, b = rows(s)
    assert a["run"] == 0 and b["run"] == 1
    assert a["source_t"][-1] < b["source_t"][0]
    np.testing.assert_allclose([coords(a)[-1, 0], coords(b)[0, 0]], [103, 106])


def test_no_hits_or_rays(tile):
    s = tile()
    s.triangles[:] = 0
    with s.chart() as c:
        r = lift(c, visible(s.fibers))
        assert r.metrics()["runs"] == 0
        assert r.metrics()["void_px"] == pytest.approx(3.5)
        w = c.physical_widths([[0.2, 0.2, 0.5, 0.5]])
        assert w.dtype.kind == "f" and np.isnan(w[0])
        assert c.physical_widths(np.empty((0, 4))).shape == (0,)
        assert not lift(c, visible([])).metrics()["pieces"]


def test_void_bar_cannot_be_repaired(tile, rows):
    s = tile(fibers=[stripe([[0.25, 0.15, 1], [3.75, 0.15, 1]])])
    row = rows(s)[0]
    assert row["width_um"] == [None] * len(row["face"])
    assert row["length_um"] == pytest.approx(175.0)


def test_duplicate_surface_overlap(tile):
    s = tile()
    s.uv_px[:, 3:, :] = s.uv_px[:, :2, :]
    s.triangles[:, 1:3] = 0
    with s.chart() as c:
        r = c.intervals([[0.15, 0.3, 0.9, 0.3], [1.3, 0.3, 1.6, 0.3]])
        np.testing.assert_allclose(r, [[0, -2, 0, 1], [1, -1, 0, 1]])
        assert np.isnan(c.physical_widths([[0.15, 0.3, 0.9, 0.3]])[0])


@pytest.mark.parametrize(
    "ray",
    [[0, 1, 1, 0], [0.3, 1, 3.8, 1], [1, 0.1, 1, 4], [0, 0, 4, 4], [3.9, 0, 0.1, 0]],
)
def test_shared_edges_and_vertices(tile, ray):
    with tile().chart() as c:
        table = c.intervals([ray])
        assert np.all(table[:, 1] >= 0)
        assert sum(table[:, 3] - table[:, 2]) == pytest.approx(1.0)
        dx, dy = np.subtract(ray[2:], ray[:2])
        assert c.physical_widths([ray])[0] == pytest.approx(np.hypot(5 * dx, 4 * dy))


def test_separate_charts_same_xyz_never_join(tile, rows):
    s = tile(fibers=[stripe([[0.25, 0.45, 0.15], [1.75, 0.45, 0.15]])])
    s.triangles[:, 1:3] = 0
    s.uv_px[:, 3:, :] = s.uv_px[:, 1:3, :]
    s.xyz[:, 3:, :] = s.xyz[:, 1:3, :]
    a, b = rows(s)
    np.testing.assert_allclose(coords(a)[-1], coords(b)[0])


def test_observed_spans_never_follow_interpolated_links(tile, rows):
    s = tile(
        fibers=[stripe([[0.1, 2, 1], [1.2, 2, 1]], extra=[[[1.2, 2, 1], [2.1, 2, 1]]])]
    )
    with s.chart() as c:
        d = lift(c, visible(s.fibers)).metrics()
        assert d["links"] == 1 and d["runs"] == 2
        assert d["total_px"] == pytest.approx(2.0)
        assert d["arc_vx"] == pytest.approx(10.0)
    assert [r["span"] for r in rows(s)] == [0, 1]


def test_repeated_knot_keeps_source_parameters(tile, rows):
    s = tile(fibers=[stripe([[0, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 1]])])
    a, b = rows(s)
    assert a["source_t"] == [0, 1] and b["source_t"] == [2, 3]


def test_empty_observations(tile, rows):
    assert rows(tile(fibers=[stripe([]), stripe([[0, 1, 1]])])) == []
    assert rows(tile(fibers=[])) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_bad_observations(tile, bad):
    with pytest.raises(ValueError):
        visible([stripe([[0, 0, 0], [bad, 1, 0]])])
    with tile().chart() as c, pytest.raises(ValueError):
        c.intervals([[0, 0, 3, bad]])


def test_reversal(tile, rows):
    s = tile()
    f = rows(s)[0]
    s.fibers[0]["spans"][0]["points"].reverse()
    b = rows(s)[0]
    np.testing.assert_allclose(coords(b), coords(f)[::-1], atol=1e-6)
    assert f["face"] == b["face"][::-1]
    np.testing.assert_allclose(f["width_um"], b["width_um"][::-1])


def test_disabled_triangle(tile):
    s = tile()
    s.triangles[0, 0] = 1
    with s.chart() as c:
        assert c.intervals([[0.8, 0.8, 0.9, 0.9]])[0, 1] == -1
        with pytest.raises(ValueError):
            c.project([1], [[0.75, 0.75]])
        with pytest.raises(ValueError):
            c.project([0], [[0.75, 0.75]])
        with pytest.raises(ValueError):
            c.project([0.7], [[0.25, 0.25]])
        with pytest.raises(ValueError):
            c.project([-1], [[0.25, 0.25]])
        with pytest.raises(ValueError):
            c.project([32], [[0.25, 0.25]])


def test_degenerate_triangle(tile):
    s = tile()
    s.triangles[:] = 0
    s.triangles[0, 0] = 1
    s.uv_px[0, 1] = s.uv_px[0, 0]
    with s.chart() as c:
        assert c.intervals([[0.1, 0, 0.2, 0]])[0, 1] == -1
        with pytest.raises(ValueError):
            c.project([0], [[0.0, 0.0]])


def test_ambiguous_or_invalid_source(tile):
    s = tile()
    with pytest.raises(ValueError):
        Chart(s.uv_px, s.xyz, s.triangles[1:], (5, 5))
    with pytest.raises(ValueError):
        Chart(s.uv_px, s.xyz, s.triangles, (5, 0))
    s.triangles[0, 0] = 4
    with pytest.raises(ValueError):
        s.chart()
    s.triangles[0, 0] = 1
    s.xyz[0, 0, :] = -1.0
    with pytest.raises(ValueError):
        s.chart()
    s.triangles[0, 0] = 2
    c = s.chart()
    c.close()
    c.close()
    with pytest.raises(ValueError):
        c.intervals([[0.0, 0.5, 1.0, 0.5]])


def test_piecewise_linear_partition(tile):
    s = tile()
    s.triangles[1:3, 1] = 0
    rng = np.random.default_rng(1)
    rays = rng.uniform(low=-0.5, high=4.5, size=(900, 4))
    with s.chart() as c:
        t = c.intervals(rays)
        assert np.all(t[:, 3] > t[:, 2])
        ids = t[:, 0].astype(int)
        np.testing.assert_allclose(
            np.bincount(ids, t[:, 3] - t[:, 2]), np.ones(len(rays))
        )
        e = np.diff(ids) == 0
        np.testing.assert_allclose(t[:-1, 3][e], t[1:, 2][e])
        v = c.intervals(rays[:, [2, 3, 0, 1]])
        for marker in (-1, -2):

            def gaps(t):
                mask = t[:, 1] == marker
                return np.bincount(
                    t[mask, 0].astype(int), t[mask, 3] - t[mask, 2], minlength=len(rays)
                )

            np.testing.assert_allclose(gaps(t), gaps(v), atol=1e-10)
