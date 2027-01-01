"""File and CLI checks. All data are generated locally."""

import gzip
import json
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import build_library as builder
from spanloom.__main__ import main
from spanloom.lift import surfaces
from spanloom.library import coords, read_runs, sample, writer
from spanloom.pcl import make_document


def test_shard_and_reader(tile, shard, tmp_path, capsys):
    a = tile()
    b = tile(name="Example_B")
    b.triangles[1, 1] = 0
    src = shard(tmp_path / "source.parquet", [a, b])
    dst = tmp_path / "derived.parquet"
    example = list(surfaces(src, batch=1))
    np.testing.assert_allclose(example[1].uv_px, b.uv_px)
    np.testing.assert_allclose(example[1].xyz, b.xyz)
    np.testing.assert_array_equal(example[1].triangles, b.triangles)
    main(["build", str(src), str(dst)])
    assert json.loads(capsys.readouterr().out)["runs"] == 3
    main(["inspect", str(dst)])
    doc = json.loads(capsys.readouterr().out)
    assert doc["fiber_labels"] == 2 and doc["runs"] == 3
    assert doc["length_mm"] == pytest.approx(0.3)
    assert len(list(read_runs(dst, patch="Example_B"))) == 2
    assert not list(read_runs(dst, patch="nonsense"))
    res = list(read_runs(dst))
    assert len(res) == 3
    assert res[0]["key"] == "Example_A/0/0/0"
    assert res[2]["key"] == "Example_B/0/0/1"
    assert all(
        len(x["face"]) == len(x["width_um"]) == len(x["source_t"]) - 1 for x in res
    )
    assert all(np.all(np.diff(x["source_t"]) > 0) for x in res)
    assert res[0]["pitch_um"] == 10 and res[0]["level"] == 2
    assert res[0]["fiber_id"] == 20


def test_writer_transaction(tmp_path, rows):
    p = tmp_path / "test.parquet"

    def mid_failure():
        yield from rows()
        raise RuntimeError("Stopped")

    with pytest.raises(RuntimeError):
        writer(p, mid_failure())
    assert not p.exists() and not list(tmp_path.iterdir())
    assert writer(p, rows()) == 1
    content = p.read_bytes()
    with pytest.raises(FileExistsError):
        writer(p, [])
    assert p.read_bytes() == content


def test_wrong_input_format(tmp_path):
    path = tmp_path / "invalid.parquet"
    pq.write_table(pa.table({"id": ["A"]}), path)
    with pytest.raises(ValueError):
        list(read_runs(path))


def test_round_trip_unknown_widths(tmp_path, rows):
    path = tmp_path / "runs.parquet"
    assert writer(path, rows(widths=False)) == 1
    row = next(read_runs(path))
    assert set(row["width_um"]) == {None}
    np.testing.assert_allclose(row["width_px"], 1.0)
    assert row["length_um"] == pytest.approx(175.0)


def test_sampling(rows):
    row = rows()[0]
    x = coords(row)
    p = sample(row, step_um=42.0)
    assert len(p) == 6
    np.testing.assert_allclose(p[[0, -1]], x[[0, -1]])
    np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=0), axis=1) * 10, 35.0)
    with pytest.raises(ValueError):
        sample(row, step_um=1e-9)
    with pytest.raises(ValueError):
        sample(dict(row, offset_xyz=[[0, 0, 0], [0, 0, 0]]))


@pytest.mark.parametrize("step", [-0.1, 0.0, np.nan, np.inf])
def test_bad_step(rows, step):
    with pytest.raises(ValueError):
        sample(rows()[0], step_um=step)
    with pytest.raises(ValueError):
        make_document(rows(), step_um=step)


def test_subsets_and_point_identity(rows, tile):
    a, b = rows() + rows(tile(name="Example_B"))
    args = dict(min_um=100, step_um=44)
    doc = make_document([a, b], **args)
    assert "coordinates" not in doc
    assert doc["vc_pointcollections_json_version"] == "1"
    ca, cb = doc["collections"].values()
    assert set(ca["points"]).isdisjoint(cb["points"])
    assert len(ca["points"]) == 5
    assert ca["uuid"] != cb["uuid"]
    assert uuid.UUID(ca["uuid"]).version == 5
    assert all(p["wind_a"] is None for p in cb["points"].values())
    assert ca["metadata"]["winding_is_absolute"] is False
    assert make_document([b], **args)["collections"]["1"]["uuid"] == cb["uuid"]
    bind = make_document([a], volume_id="demo", scale_factor=0.25, **args)
    assert bind["coordinates"] == {"volume_uuid": "demo", "scale_factor": 0.25}
    assert bind["collections"]["1"]["uuid"] != ca["uuid"]
    assert ca["points"] == bind["collections"]["1"]["points"]
    dense = make_document([a], min_um=100, step_um=10.0)
    assert dense["collections"]["1"]["uuid"] != ca["uuid"]
    assert make_document([a], **args)["collections"]["1"] == ca


@pytest.mark.parametrize(
    "options",
    [
        {"volume_id": "a"},
        {"scale_factor": 0.5},
        {"volume_id": "", "scale_factor": 1},
        {"volume_id": "x", "scale_factor": 0.0},
        {"volume_id": "x", "scale_factor": np.nan},
        {"volume_id": " x", "scale_factor": 0.25},
        {"min_um": np.inf},
        {"min_um": -1},
    ],
)
def test_bad_frame(rows, options):
    with pytest.raises(ValueError):
        make_document(rows(), **options)


@pytest.mark.parametrize(
    "field,new",
    [("level", 0), ("pitch_um", 12), ("scan", "other"), ("scroll", "other")],
)
def test_mixed_scans(rows, field, new):
    row = rows()[0]
    second = dict(row, key="B/0/0/0")
    second[field] = new
    with pytest.raises(ValueError, match="Split"):
        make_document([row, second], min_um=1)


def test_empty_or_duplicate_selection(rows):
    r = rows()[0]
    with pytest.raises(ValueError):
        make_document([r, r], min_um=1)
    with pytest.raises(ValueError):
        make_document([r], min_um=500.0)
    with pytest.raises(ValueError):
        make_document([], min_um=1)


def test_cli_pcl(rows, tile, tmp_path, capsys):
    path = tmp_path / "runs.parquet"
    out = tmp_path / "points.json"
    writer(path, rows() + rows(tile(name="B")))
    cmd = [
        "pcl",
        str(path),
        str(out),
        "--patch",
        "B",
        "--min-um",
        "0",
        "--step-um",
        "50",
    ]
    main(cmd)
    stats = json.loads(capsys.readouterr().out)
    assert stats == dict(collections=1, frame="unbound", points=5)
    doc = json.loads(out.read_text())
    assert doc["collections"]["1"]["name"] == "Spanloom B/0/0/0"
    with pytest.raises(FileExistsError):
        main(cmd)
    assert doc == json.loads(out.read_text())


def cache_part(src, tmp_path):
    sig = builder.signature()
    rec = dict(name=src.name, size=src.stat().st_size, sha256=builder.sha(src))
    entry = (src, rec, tmp_path, sig)
    return builder.convert(entry), entry


def test_rebuild_cache_and_partition(shard, tile, tmp_path):
    aa = tile()
    bb = tile(name="B", specimen="Second")
    cc = tile(name="C", fibers=[])
    ab = tile(name="D")
    src = shard(tmp_path / "source.parquet", [aa, bb, cc])
    more = shard(tmp_path / "other.parquet", [ab])
    part, entry = cache_part(src, tmp_path)
    assert builder.convert(entry) == part
    part2, _ = cache_part(more, tmp_path)
    lib = tmp_path / "build"
    lib.mkdir()
    c = builder.assemble([part, part2], lib)
    assert len(c["specimens"]) == 2
    assert c["totals"]["patches"] == 4 and c["totals"]["runs"] == 3
    assert c["totals"]["length_um"] == pytest.approx(525)
    with gzip.open(lib / c["index"]["file"]) as f:
        assert [json.loads(x)["id"] for x in f] == ["Example_A", "B", "C", "D"]
    assert [x["patch"] for x in read_runs(lib / "Example.parquet")] == [
        "Example_A",
        "D",
    ]
    assert len(list(read_runs(lib / "Second.parquet"))) == 1
    for item in c["specimens"]:
        assert builder.sha(lib / item["file"]) == item["sha256"]
    with (part / "patches.jsonl").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Invalid cache"):
        builder.convert(entry)


def test_check_input_hash(shard, tile, tmp_path):
    src = shard(tmp_path / "source.parquet", [tile()])
    _, entry = cache_part(src, tmp_path)
    src.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="modified"):
        builder.convert(entry)


def test_duplicate_ids(shard, tile, tmp_path):
    src = shard(tmp_path / "source.parquet", [tile(), tile()])
    part, _ = cache_part(src, tmp_path)
    dst = tmp_path / "build"
    dst.mkdir()
    with pytest.raises(ValueError, match="Repeated patch ID"):
        builder.assemble([part], dst)


def test_invalid_specimen(shard, tile, tmp_path):
    src = shard(tmp_path / "source.parquet", [tile(specimen="../bad")])
    part, _ = cache_part(src, tmp_path)
    dst = tmp_path / "build"
    dst.mkdir()
    with pytest.raises(ValueError, match="specimen"):
        builder.assemble([part], dst)
    assert not (tmp_path / "bad.parquet").exists()
