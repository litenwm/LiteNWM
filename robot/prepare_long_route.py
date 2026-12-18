"""Package an existing Go2 teach recording for offline or board use."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/v70_go2_orin"))
from v70_long_route import SCHEMA, check_package, digest, read_poses


def select_anchors(rows, spacing):
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive")
    selected = [rows[0]]
    arc = 0.0
    for prev, cur in zip(rows, rows[1:]):
        a, b = prev["pose"], cur["pose"]
        arc += math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
        yaw = math.remainder(b["yaw_rad"] - selected[-1]["pose"]["yaw_rad"], math.tau)
        if arc >= spacing or (arc >= spacing / 2 and abs(yaw) >= math.radians(25)):
            selected.append(cur)
            arc = 0.0
    if len(selected) > 1 and arc < spacing / 2:
        selected.pop()
    selected.append(rows[-1])
    if len(selected) < 3:
        raise ValueError("no intermediate anchor, check recording or reduce --spacing")
    return selected


def prepare(source: Path, destination: Path, spacing: float = 1.0, *,
            start_index: int | None = None) -> Path:
    source = source.resolve()
    if destination.exists():
        raise FileExistsError(f"choose a new package directory: {destination}")
    rows = read_poses(source / "frames.jsonl")
    if start_index is not None:
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start index must be a nonnegative recorded frame index")
        rows = [row for row in rows if row["index"] >= start_index]
        if not rows or rows[0]["index"] != start_index:
            raise ValueError("start index absent from teach recording")
        if len(rows) < 4:
            raise ValueError("need at least four teach frames from the selected start")
    anchors = select_anchors(rows, spacing)
    goal = source / "goal.jpg"
    goal_sha = digest(goal)
    candidates = [json.loads(line) for line in (source / "frames.jsonl").read_text().splitlines()
                  if line.strip()]
    endpoint_hashes = {r["sha256"] for r in candidates
                       if r.get("kind") == "endpoint" and r.get("sha256")}
    if endpoint_hashes and goal_sha not in endpoint_hashes:
        raise ValueError("goal.jpg does not match any recorded endpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "route"
        frames = out / "path_frames"
        frames.mkdir(parents=True)
        shutil.copyfile(goal, out / "goal.jpg")
        odom = out / "frames.jsonl"
        with odom.open("w", encoding="utf-8") as stream:
            for row in rows:
                pose = {k: row["pose"][k] for k in ("x_m", "y_m", "yaw_rad")}
                print(json.dumps(dict(kind="frame", index=row["index"], pose=pose)), file=stream)
        spec = dict(schema=SCHEMA, goal_sha256=goal_sha,
                    odometry_sha256=digest(odom), anchors=[])
        for row in anchors:
            index = row["index"]
            original = goal if row is anchors[-1] else (source / row["relative_path"]).resolve()
            if original.parent not in (source / "path_frames", source):
                raise ValueError("invalid teach frame path")
            target = frames / f"frame_{index:06d}.jpg"
            shutil.copyfile(original, target)
            sha = digest(target)
            if row is not anchors[-1] and sha != row["sha256"]:
                raise ValueError(f"teach image hash mismatch: {index}")
            spec["anchors"].append(dict(index=index, sha256=sha))
        data = json.loads((ROOT / "robot/goal.example.json").read_text())
        data.update(route_id=destination.name, taught_route=spec)
        data["goals"][0].update(image="goal.jpg", name="terminal", arrival_calibrated=False)
        manifest = out / "route.json"
        manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        check_package(manifest, out / "goal.jpg", required=True)
        out.rename(destination)
    return destination / "route.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teach_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spacing", type=float, default=1.0, help="anchor spacing in metres")
    parser.add_argument("--start-index", type=int, default=None,
                        help="First recorded frame at the intended physical start. Keep the suffix only.")
    args = parser.parse_args()
    print(prepare(args.teach_run, args.output, args.spacing, start_index=args.start_index))
