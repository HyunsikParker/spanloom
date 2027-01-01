"""Round-trip one real run per specimen through the upstream VC object tools."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from spanloom.library import read_runs
from spanloom.pcl import make_document


def call(executable, folder, *args):
    return subprocess.run(
        [str(executable.resolve()), "--db", "test.vcobj", *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )


def check_document(doc, tools):
    """Use a fresh scratch store; never open an existing project store."""
    expected = doc.get("coordinates", {"volume_uuid": None, "scale_factor": None})
    outcomes = []
    with tempfile.TemporaryDirectory() as at:
        folder = Path(at)
        src = folder / "points.json"
        src.write_text(json.dumps(doc, allow_nan=False), encoding="utf-8")
        call(
            tools / "vc_object_ingest",
            folder,
            "--author",
            "Spanloom",
            "--point-collections",
            src.name,
            "--no-progress",
        )
        for i, coll in enumerate(doc["collections"].values()):
            export = folder / f"sample-{i}.json"
            call(
                tools / "vc_object_export",
                folder,
                "--uuid",
                coll["uuid"],
                "--output",
                export.name,
            )
            saved = json.loads(export.read_text(encoding="utf-8"))["collections"]
            if len(saved) != 1:
                raise ValueError("Expected a single collection")
            item = next(iter(saved.values()))
            if any(item[key] != coll[key] for key in ("name", "uuid", "spanloom")):
                raise ValueError("Collection identity changed")
            if item["coordinates"] != expected or item["winding_is_absolute"]:
                raise ValueError("Unexpected frame or absolute winding")
            nodes = item["points"]
            if set(nodes) != set(coll["points"]):
                raise ValueError("Point IDs changed")
            if any(v["wind_a"] is not None or v.get("links") for v in nodes.values()):
                raise ValueError("Unexpected turn number or link")

            def xyz(group):
                return np.array(
                    [group["points"][n]["p"] for n in sorted(nodes, key=int)],
                    dtype=float,
                )

            ds = np.linalg.norm(xyz(item) - xyz(coll), axis=1)
            if not np.isfinite(ds).all():
                raise ValueError("Invalid coordinates")
            outcomes.append(
                dict(
                    run=coll["spanloom"]["run"],
                    points=len(ds),
                    max_error_vx=float(ds.max()),
                    rms_error_vx=float(np.sqrt((ds**2).mean())),
                )
            )
    return outcomes


def first_long(path):
    return next(row for row in read_runs(path) if row["length_um"] >= 500.0)


def trial(folder, tools):
    catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
    checks = []
    for e in catalog["specimens"]:
        f = folder / e["file"]
        if f.parent != folder or f.is_symlink():
            raise ValueError("Unexpected file")
        with f.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != e["sha256"]:
                raise ValueError("Incorrect library hash")
        row = first_long(f)
        if row["scroll"] != e["scroll"]:
            raise ValueError("Wrong specimen")
        doc = make_document([row])
        result = check_document(doc, tools)
        checks.append(dict(scroll=row["scroll"], **result[0]))
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument(
        "bin", type=Path, help="Folder containing vc_object_ingest and vc_object_export"
    )
    args = p.parse_args()
    print(json.dumps(trial(args.library, args.bin), indent=2, allow_nan=False))
