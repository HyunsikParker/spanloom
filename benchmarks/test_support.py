"""Independent guard-interval fixtures and coverage tests."""

import numpy as np
import pytest

from spanloom.gaps import (
    GUARD,
    blocks,
    densify,
    distinct_cells,
    length_parameter,
    report,
    separate,
    supplements,
)
from spanloom.library import coords
from spanloom.pcl import make_document
from benchmarks.coverage import distance


def segment(x=210, y=0, key="panel/0/0/0"):
    return dict(
        key=key,
        patch=key.split("/")[0],
        scroll="s",
        scan="s/2",
        level=2,
        pitch_um=10.0,
        origin_xyz=[300, 100, 900],
        offset_xyz=[[0, y, 0], [x, y, 0]],
        length_um=x * 10.0,
    )


def test_window_grid():
    s = blocks([segment()])
    assert len(s) == 4 and s.samples.shape == (4, 11, 3)
    np.testing.assert_allclose(s.start, [0.05, 0.55, 1.05, 1.55])
    np.testing.assert_allclose(s.samples[0, 0], [3.05, 1, 9])
    np.testing.assert_allclose(s.samples[-1, -1], [5.05, 1, 9])
    np.testing.assert_allclose(np.diff(s.samples[:, :, 0]), 0.05)


def test_empty_and_short():
    s = blocks([segment(49)])
    assert s.samples.shape == (0, 11, 3) and len(s) == 0
    assert not supplements(s, np.array([], bool))
    assert report(s, np.array([], bool))["center_cells"]["min"] == 0


def test_reference_chord():
    p = np.array(
        [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.201, 0.0, 0.0], [0.201, 0.0, 0.0]]
    )
    cloud = densify(p)
    assert np.array_equal(cloud[: len(p)], p)
    assert np.max(np.diff(np.sort(cloud[:, 0]))) <= 0.02000000001
    d = distance(np.array([[0.10, 0.0, 0.0]]), cloud)
    assert d[0] <= 0.01000000001


def test_strict_margin():
    assert GUARD == pytest.approx(0.535)
    a = np.full((3, 11), np.inf)
    a[0, 10] = 0.535
    a[1, 3] = 0.5351
    a[2, 0] = 0.0
    assert list(separate(a)) == [False, True, False]
    a[1, 5] = np.nan
    with pytest.raises(ValueError):
        separate(a)
    with pytest.raises(ValueError):
        separate(a[:, 1:])


def test_joint_safety_margin():
    # Worst-case perturbations of a window probe and a reference point.
    a = np.array([[0, 0, 0], [1, 1, 1]], float)
    shifted = a + np.array([0.5351, 0.0, 0.0])
    assert (
        np.linalg.norm((a[0] + [0.025, 0.0, 0.0]) - (shifted[0] - [0.01, 0.0, 0.0]))
        > 0.50
    )


def test_preserve_intervening_corner():
    row = segment()
    row["offset_xyz"] = [[0.0, 0, 0], [82.0, 0, 0], [82.0, 128.0, 0]]
    s = blocks([row])
    result = supplements(s, np.ones(4, bool))
    assert len(result) == 1
    r = result[0]
    assert r["key"].endswith("@0:4")
    np.testing.assert_allclose(
        coords(r), [[305, 100, 900], [382, 100, 900], [382, 223, 900]]
    )
    assert length_parameter(coords(r))[-1] == pytest.approx(200)
    assert r["length_um"] == pytest.approx(2000.0)
    assert len(make_document(result)["collections"]) == 1


def test_no_join_across_rejected_interval():
    s = blocks([segment(310)])
    rows = supplements(s, np.array([True, True, False, True, True, True]))
    assert [r["key"].split("@")[1] for r in rows] == ["0:2", "3:6"]
    assert coords(rows[0])[-1, 0] + 50 == pytest.approx(coords(rows[1])[0, 0])


def test_choose_longest_and_tie_break():
    inputs = [segment(key="c/0/0/0"), segment(key="a/0/0/0"), segment(key="b/0/0/0")]
    for collection in [inputs, inputs[::-1]]:
        s = blocks(collection)
        r = supplements(s, np.ones(len(s), bool))
        assert len(r) == 1 and r[0]["key"].startswith("a/")
    s = blocks([segment(x=170, key="a/0/0/0"), segment(x=180, key="b/0/0/0")])
    mask = np.array([True, False, False, True, True, True])
    r = supplements(s, mask)
    assert len(r) == 1 and r[0]["key"].startswith("b/")


def test_owner_boundary():
    s = blocks([segment(), segment(y=400, key="q/0/0/0")])
    records = supplements(s, np.ones(len(s), bool))
    assert len(records) == 2
    assert len(make_document(records)["collections"]) == 2
    assert report(s, np.ones(len(s), bool))["patches"] == 2


def test_known_clearance():
    s = blocks([segment()])
    ref = np.array([[3.8, 1.0, 9.0], [3.8, 1.0, 9.001]])
    d = distance(s.samples, ref)
    assert list(separate(d)) == [False, False, False, True]
    assert report(s, separate(d))["windows"] == 1


def test_grid_phases():
    q = np.array([[0.99, 0, 0], [1.01, 0, 0], [1.01, 0, 0]])
    assert distinct_cells(q) == dict(min=1, max=2, at_origin=2)


@pytest.mark.parametrize(
    "bad", [np.zeros(4), np.zeros(3, bool), np.zeros((4, 1), bool)]
)
def test_bad_mask(bad):
    with pytest.raises(ValueError):
        supplements(blocks([segment()]), bad)


def test_probe_spacing_on_turns():
    rng = np.random.default_rng(6)
    pts = rng.normal(size=(130, 3)).cumsum(axis=0) * 6
    s = blocks([dict(segment(), offset_xyz=pts.tolist())])
    assert len(s) > 15
    spacings = np.linalg.norm(np.diff(s.samples, axis=1), axis=2)
    assert np.all(spacings <= 0.0500000001)
    assert np.min(spacings) < 0.048


def test_zero_width_seams_are_not_bridged():
    s = blocks([segment(x=49), segment(x=49, key="panel/0/1/0")])
    assert len(s) == 0
