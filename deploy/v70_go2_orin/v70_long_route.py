"""Portable teach-and-repeat assets shared by preflight and the live node."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from PIL import Image

SCHEMA = "v70_taught_route_v1"
MAX_ANCHORS = 256


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_poses(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "frame":
            continue
        i = row["index"]
        if type(i) is not int or i < 0 or (rows and i <= rows[-1]["index"]):
            raise ValueError("teach frame indices must be strictly increasing")
        pose = row["pose"]
        if not all(math.isfinite(float(pose[k])) for k in ("x_m", "y_m", "yaw_rad")):
            raise ValueError(f"non-finite pose at frame {i}")
        rows.append(row)
    if len(rows) < 4:
        raise ValueError("need at least four teach frames with odometry")
    return rows


def check_package(manifest: Path, goal: Path, *, required: bool) -> list[str]:
    spec = json.loads(manifest.read_text(encoding="utf-8")).get("taught_route")
    if not required and spec is None:
        return []
    if not required:
        raise ValueError("use robot/run_long_route.bash for a taught route package")
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValueError("missing taught route package, run robot/prepare_long_route.py")
    import cv2
    cv2.SIFT_create(nfeatures=800)
    root = manifest.resolve().parent
    if goal.resolve() != root / "goal.jpg" or digest(goal) != spec["goal_sha256"]:
        raise ValueError("terminal image mismatch")
    if goal.with_name(goal.name + ".visual.json").exists():
        raise ValueError("packaged routes cannot also load a separate visual profile")
    path = root / "frames.jsonl"
    if digest(path) != spec["odometry_sha256"]:
        raise ValueError("teach odometry hash mismatch")
    rows = read_poses(path)
    indices = {row["index"] for row in rows}
    anchors = spec["anchors"]
    if not 2 <= len(anchors) <= MAX_ANCHORS:
        raise ValueError("invalid anchor count")
    numbers = [a["index"] for a in anchors]
    if (any(type(n) is not int or n not in indices for n in numbers)
            or sorted(set(numbers)) != numbers
            or numbers[0] != rows[0]["index"] or numbers[-1] != rows[-1]["index"]):
        raise ValueError("route anchors must span the recorded poses in order")
    names = []
    for anchor in anchors:
        name = f"frame_{anchor['index']:06d}.jpg"
        path = root / "path_frames" / name
        if path.resolve() != path or digest(path) != anchor["sha256"]:
            raise ValueError(f"invalid anchor or hash mismatch: {name}")
        with Image.open(path) as im:
            im.load()
        names.append(name)
    if anchors[-1]["sha256"] != spec["goal_sha256"]:
        raise ValueError("terminal anchor must be the route goal")
    return names
