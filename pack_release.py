"""Create deterministic release assets with the source notices beside every copy."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parent
PREFIX = "Spanloom-1.0.0/"
NOTICE = ("LICENSE", "ATLAS-LICENSE.txt", "NOTICE.txt")


def digest(src):
    with src.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bundle(dest, items):
    hashes = {p.name: digest(p) for p in items}
    if len(hashes) != len(items):
        raise ValueError("Duplicate asset name")
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_STORED) as z:
        for path in items:
            if not re.fullmatch("[A-Za-z0-9._-]+", path.name) or path.is_symlink():
                raise ValueError("Unexpected filename")
            zi = zipfile.ZipInfo(PREFIX + path.name, (2027, 1, 1, 0, 0, 0))
            zi.external_attr = 0o100644 << 16
            zi.create_system = 3
            with z.open(zi, "w") as output, path.open("rb") as f:
                shutil.copyfileobj(f, output, length=1024 * 1024)
    with zipfile.ZipFile(dest) as z:
        if z.namelist() != [PREFIX + k for k in hashes]:
            raise ValueError("Incorrect archive index")
        for name, expected in hashes.items():
            with z.open(PREFIX + name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ArithmeticError(name)
    return dict(name=dest.name, bytes=dest.stat().st_size, sha256=digest(dest))


def release(folder, dest):
    inventory = folder / "catalog.json"
    meta = json.loads(inventory.read_text(encoding="utf-8"))
    assets = meta["specimens"]
    if len(assets) != 36 or meta["format"] != "spanloom/1" or meta["license"] != "MIT":
        raise ValueError("Incomplete catalog")
    names = set()
    for item in assets:
        name = item["scroll"]
        if (
            not re.fullmatch("PHerc[A-Za-z0-9]+", name)
            or item["file"] != name + ".parquet"
            or name in names
        ):
            raise ValueError("Invalid specimen name")
        names.add(name)
        for frame in item["frames"]:
            u = urlsplit(frame["scan"])
            if (
                u.scheme != "https"
                or u.netloc
                not in (
                    "dl.ash2txt.org",
                    "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com",
                )
                or u.query
                or u.fragment
            ):
                raise ValueError("Unexpected scan reference")
    if meta["index"]["file"] != "patches.jsonl.gz":
        raise ValueError("Unrecognized index")
    for record in [*assets, meta["index"]]:
        src = folder / record["file"]
        if src.stat().st_size != record["bytes"] or digest(src) != record["sha256"]:
            raise ValueError("Release input changed")
    with gzip.open(folder / meta["index"]["file"], "rt", encoding="utf-8") as index:
        frames = {e["scroll"]: {f["scan"] for f in e["frames"]} for e in assets}
        ids = set()
        for line in index:
            entry = json.loads(line)
            if entry["scan"] not in frames[entry["scroll"]] or entry["id"] in ids:
                raise ValueError("Invalid patch index")
            ids.add(entry["id"])
        if len(ids) != meta["totals"]["patches"]:
            raise ValueError("Truncated patch index")
    dest.mkdir()
    notices = [ROOT / x for x in NOTICE]
    full = notices + [inventory, folder / meta["index"]["file"]]
    out = {}
    for r in assets:
        name = r["scroll"]
        src = folder / r["file"]
        full.append(src)
        out[name] = bundle(dest / f"Spanloom-1.0.0-{name}.zip", notices + [src])
    out["all"] = bundle(dest / "Spanloom-1.0.0.zip", full)
    records = sorted(out.values(), key=lambda r: r["name"])
    (dest / "SHA256SUMS").write_bytes(
        "".join(r["sha256"] + "  " + r["name"] + "\n" for r in records).encode()
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(json.dumps(release(args.library, args.dest), indent=2))
