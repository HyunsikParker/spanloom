"""Export one VC point collection per observed run, never per fiber ID."""

from __future__ import annotations

import hashlib
import json
import math
import uuid


from .library import RELEASE, sample

NAMESPACE = uuid.UUID("26f9076f-6328-51f3-a7bf-462845bc913a")


def make_document(
    rows, *, step_um=150.0, min_um=500.0, volume_id=None, scale_factor=None
):
    """Write one scan frame. Bind it only when the caller supplies both values."""
    if (
        not math.isfinite(step_um)
        or step_um <= 0
        or not math.isfinite(min_um)
        or min_um < 0
    ):
        raise ValueError(
            "Expected positive spacing and a nonnegative minimum length in micrometers"
        )
    if (volume_id is None) != (scale_factor is None):
        raise ValueError("A volume ID and scale factor must be given together")
    if volume_id is not None:
        if (
            not isinstance(volume_id, str)
            or not volume_id.strip()
            or volume_id != volume_id.strip()
        ):
            raise ValueError("Pass the exact catalog ID")
        if not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("Expected stored units per catalog voxel")
    groups = {}
    doc = {"vc_pointcollections_json_version": "1", "collections": groups}
    if volume_id is not None:
        doc["coordinates"] = dict(
            volume_uuid=volume_id, scale_factor=float(scale_factor)
        )
    frame = None
    point = 1
    keys = set()
    for row in rows:
        key = row["key"]
        if key in keys:
            raise ValueError("Duplicate run key: " + key)
        keys.add(key)
        here = (row["scroll"], row["scan"], row["level"], row["pitch_um"])
        if frame is None:
            frame = here
        if here != frame:
            raise ValueError("Split by scan, level and pitch before exporting")
        if not math.isfinite(row["length_um"]) or row["length_um"] < 0:
            raise ValueError("Invalid run length")
        if row["length_um"] < min_um or not row["length_um"]:
            continue
        xyz = sample(row, step_um=step_um)
        # Stable record identities across exports of subsets. Sampled geometry
        # and coordinate metadata participate, independent of document order.
        payload = json.dumps(
            [RELEASE, key, here, doc.get("coordinates")], separators=(",", ":")
        )
        fingerprint = hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest()
        ident = str(uuid.uuid5(NAMESPACE, payload + ":" + fingerprint))
        nodes = {}
        for p in xyz:
            nodes[str(point)] = {"p": p.tolist(), "wind_a": None}
            point += 1
        groups[str(len(groups) + 1)] = {
            "name": "Spanloom " + key,
            "uuid": ident,
            "color": [0.04, 0.6, 0.51],
            "metadata": {"winding_is_absolute": False},
            "winding_is_absolute": False,
            "points": nodes,
            "spanloom": {
                "run": key,
                "source": RELEASE,
                "scan": here[1],
                "level": here[2],
                "pitch_um": here[3],
            },
        }
    if not groups:
        raise ValueError("No positive-length run passed this selection")
    return doc
