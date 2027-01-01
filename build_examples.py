"""Package a small unbound VC point collection file for every displayed panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile

from pack_release import ROOT, NOTICE, bundle
from spanloom.library import read_runs
from spanloom.pcl import make_document


def write(library, examples, out):
    out.mkdir()
    result = {}
    for name, patch in sorted(examples.items()):
        if not re.fullmatch("PHerc[A-Za-z0-9]+", name) or not patch.startswith(
            name + "-"
        ):
            raise ValueError("Invalid chart reference")
        rows = list(read_runs(library / (name + ".parquet"), patch))
        if not rows or any(r["scroll"] != name for r in rows):
            raise ValueError("Unexpected specimen")
        doc = make_document(rows, step_um=150.0, min_um=0.0)
        with tempfile.TemporaryDirectory(dir=out) as temp:
            file = Path(temp) / (patch + ".json")
            file.write_text(
                json.dumps(doc, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
            entry = bundle(out / (name + ".zip"), [ROOT / n for n in NOTICE] + [file])
            result[name] = dict(
                patch=patch,
                collections=len(doc["collections"]),
                points=sum(len(x["points"]) for x in doc["collections"].values()),
                **entry,
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    examples = json.loads(
        (ROOT / "benchmarks/examples.json").read_text(encoding="utf-8")
    )
    print(json.dumps(write(args.library, examples, args.out), indent=2))
