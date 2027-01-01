"""Copy the public comparison inputs into a local research directory."""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import tempfile
import os
import time

ROOT = Path(__file__).resolve().parent
HOST = "https://dl.ash2txt.org/datasets/spiral_datasets/"
SITES = {
    "P": HOST + "PHercParis4/eval_fibers/",
    "H": HOST + "PHerc0332/20251211183505/fibers/manual/hub_fibers_266/",
}
RAYS = HOST + "PHercParis4/winding_inference/"


class Listing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.members = set()

    def handle_starttag(self, tag, attrs):
        value = dict(attrs).get("href") or ""
        if tag == "a" and re.fullmatch(r"[a-zA-Z0-9_-]+[.]json", value):
            self.members.add(value)


def list_records(session, key, count):
    html = fetch(session, SITES[key], 500000).decode("utf-8")
    parser = Listing()
    parser.feed(html)
    members = sorted(parser.members)
    if len(members) != count:
        raise ValueError("Reference directory changed")
    return members


def fetch(session, url, limit):
    time.sleep(0.12)
    with session.get(url, stream=True, allow_redirects=False, timeout=(10, 45)) as r:
        if r.status_code != 200:
            raise ValueError(f"Public input unavailable (HTTP {r.status_code})")
        data = bytearray()
        for chunk in r.iter_content(1024 * 128):
            if len(data) + len(chunk) > limit:
                raise ValueError("Unexpected input size")
            data.extend(chunk)
        return data


def check_or_write(dest, record, get):
    if dest.is_symlink():
        raise ValueError("Use a plain file")
    if dest.exists():
        if not dest.is_file() or dest.stat().st_size != record["size"]:
            raise ValueError(f"Unexpected local input: {dest.name}")
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"Checksum mismatch: {dest.name}")
        return
    buf = get()
    if (
        len(buf) != record["size"]
        or hashlib.sha256(buf).hexdigest() != record["sha256"]
    ):
        raise ValueError(f"Archive changed: {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        p = Path(temp) / "part"
        p.write_bytes(buf)
        os.link(p, dest)


def populate(folder, session, manifest):
    if manifest["directories"] != SITES or manifest["rays_url"] != RAYS:
        raise ValueError("Unexpected source")
    lists = {}

    def get_record(record):
        tag = record["group"]
        if tag not in lists:
            lists[tag] = list_records(session, tag, {"P": 645, "H": 266}[tag])
        return fetch(
            session, SITES[tag] + lists[tag][record["ordinal"]], record["size"]
        )

    for idx, record in enumerate(manifest["fibers"]):
        tag, number = record["group"], record["ordinal"]
        if tag not in SITES or not 0 <= number < {"P": 645, "H": 266}[tag]:
            raise ValueError("Unexpected line ID")
        f = folder / "lines" / f"{tag}{number:04}.json"
        check_or_write(f, record, lambda: get_record(record))
        if (idx + 1) % 100 == 0:
            print(idx + 1, "lines checked", flush=True)
    for name, record in sorted(manifest["crossings"].items()):
        if not re.fullmatch(
            r"shard_[0-6]/(crossing_level|crossing_offsets|crossing_t|ray_origin_zyx|ray_step_zyx)[.]npy",
            name,
        ):
            raise ValueError("Unexpected crossing ID")
        f = folder / "winding_inference" / name
        check_or_write(f, record, lambda: fetch(session, RAYS + name, record["size"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    import requests

    manifest = json.loads((ROOT / "references.json").read_text(encoding="utf-8"))
    print("Source terms: https://dl.ash2txt.org/LICENSE.txt")
    with requests.Session() as session:
        session.trust_env = False
        session.headers.update(
            {"User-Agent": "Spanloom/1 (Vesuvius public reference comparison)"}
        )
        populate(args.folder, session, manifest)
    print("Checked 911 line files and 35 arrays.")


if __name__ == "__main__":
    main()
