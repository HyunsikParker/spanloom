"""Boundary, axis-order, provenance and index checks on synthetic boxes."""

import copy

import numpy as np
import pytest

from spanloom.library import writer
from spanloom.window import WindowReader, clip, cut, save


FRAME = ("Demo", "demo.zarr/2", 2, 8.0)
START = [40, 20, 10]
SHAPE = [7, 8, 9]


def row(key="a", offset=0):
    return dict(
        key=key,
        patch="Demo-A",
        scroll=FRAME[0],
        scan=FRAME[1],
        level=FRAME[2],
        pitch_um=FRAME[3],
        fiber_index=0,
        fiber_id=0,
        span=1,
        run=0,
        score=1.0,
        span_score=0.8,
        origin_xyz=[10 + offset, 20, 40],
        offset_xyz=[[-4, 0, 1], [4, 2, 3], [12, 4, 5], [4, 6, 7]],
        source_t=[0.0, 0.4, 1.0, 2.0],
        face=[5, 7, 9],
        width_um=[None, 4.0, 8.0],
        width_px=[1.0, 2.0, 3.0],
        length_um=100.0,
    )


def test_exit_and_point_contact():
    data = cut([row()], FRAME, START, SHAPE)
    # The third piece just touches x=8, z=6 without entering.
    np.testing.assert_allclose(
        data["segments_zyx"], [[[2, 1, 0], [3, 2, 4]], [[3, 2, 4], [4, 3, 8]]]
    )
    np.testing.assert_allclose(data["source_t"], [[0.2, 0.4], [0.4, 0.7]])
    np.testing.assert_allclose(data["width_um"], [np.nan, 4.0])
    assert data["face"].tolist() == [5, 7]
    assert data["piece"].tolist() == [0, 1]
    assert data["keys"].tolist() == ["a"]
    assert data["run"].tolist() == [0, 0]
    assert int(data["level"]) == 2


def test_no_implicit_bridge_or_reversal():
    a = row()
    b = row("b")
    b["offset_xyz"].reverse()
    data = cut([a, b], FRAME, START, SHAPE)
    assert data["run"].tolist() == [0, 0, 1, 1]
    assert data["piece"].tolist() == [0, 1, 1, 2]
    p = data["segments_zyx"]
    np.testing.assert_allclose(p[:2], p[2:][::-1, ::-1])
    assert all(not v.dtype.hasobject for v in data.values())


def test_parallel_boundary_and_single_plane():
    a = row()
    a["offset_xyz"] = [[-4, 0, 1], [4, 0, 2], [12, 0, 3], [4, 1, 4]]
    x = cut([a], FRAME, START, [5, 1, 9])
    assert x["piece"].tolist() == [0, 1]
    assert (x["segments_zyx"][:, :, 1] == 0).all()


@pytest.mark.parametrize(
    "a,b,n",
    [
        ((-1, 0, 0), (2, 0, 0), 1),
        ((-1, 0, 0), (0, 0, 0), 0),
        ((-1, 1, 0), (1, -1, 0), 0),
        ((0, 0, 0), (0, 0, 0), 0),
        ((0, 0, 0), (1, 1, 1), 1),
        ((0, 0, 1.001), (1, 1, 1.001), 0),
        ((1, 1, 0), (-1, 0, 1), 1),
        ((-3, 1, 1), (4, 1, 1), 1),
        ((0, 1, 0), (0, 1, 1), 1),
    ],
)
def test_contact(a, b, n):
    ids, t = clip([a, b], [0, 0, 0], [1, 1, 1])
    assert len(ids) == n
    assert t.shape == (n, 2)
    if n:
        j, _ = clip([b, a], [0, 0, 0], [1, 1, 1])
        assert len(j) == n
        assert np.all(t[:, 1] > t[:, 0])


@pytest.mark.parametrize(
    "start,shape",
    [
        ([-1, 2, 3], SHAPE),
        (START, [3, 0, 7]),
        ([0.0, 0.0, 0.0], SHAPE),
        (START, [1, 2]),
        (START, [True, True, True]),
        ([1, 2**33, 1], SHAPE),
    ],
)
def test_invalid_box(start, shape):
    with pytest.raises(ValueError):
        cut([], FRAME, start, shape)


def test_empty_and_small_window(tmp_path):
    path = tmp_path / "empty.npz"
    data = cut([row()], FRAME, [1, 1, 0], SHAPE)
    save(path, data)
    with np.load(path, allow_pickle=False) as result:
        assert result["segments_zyx"].shape == (0, 2, 3)
        assert result["keys"].dtype.kind == "U"
        assert not len(result["keys"])
        assert not any(result[k].dtype.hasobject for k in result)
    with pytest.raises(FileExistsError):
        save(path, data)
    with pytest.raises(ValueError):
        save(tmp_path / "bad.npz", dict(q=np.array([None], object)))


def test_mixed_or_duplicate():
    with pytest.raises(ValueError):
        cut([row(), row()], FRAME, START, SHAPE)
    with pytest.raises(ValueError):
        cut([dict(row(), level=3)], FRAME, START, SHAPE)


def test_index_past_first_group(tmp_path):
    path = tmp_path / "runs.parquet"
    rows = [row(f"far{i}", 10000 + i) for i in range(256)]
    rows.extend([row("near"), row("other", 2), row("empty", 150)])
    writer(path, rows)
    with WindowReader(path) as reader:
        assert reader.frame == FRAME
        assert len(reader.bounds) == 2
        chosen = list(reader.candidates(START, SHAPE))
        assert [g for g, _ in chosen] == [1]
        assert chosen[0][1].tolist() == [0, 1]
        assert not list(reader.candidates([0, 0, 0], [1, 1, 1]))
        data = reader.read(START, SHAPE)
        empty = reader.read([8, 1, 0], [3, 8, 6])
    assert empty["segments_zyx"].shape == (0, 2, 3)
    truth = cut(rows, FRAME, START, SHAPE)
    for k in truth:
        np.testing.assert_equal(data[k], truth[k])


def test_incompatible_file(tmp_path):
    path = tmp_path / "bad.parquet"
    a = row()
    b = copy.deepcopy(a)
    b["pitch_um"] = 12.0
    writer(path, [a, b])
    with pytest.raises(ValueError, match="scan frame"):
        WindowReader(path)


def test_nan_rejected():
    bad = row()
    bad["offset_xyz"][1][2] = np.nan
    with pytest.raises(ValueError):
        cut([bad], FRAME, START, SHAPE)
