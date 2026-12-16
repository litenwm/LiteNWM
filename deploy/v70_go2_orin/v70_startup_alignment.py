"""Conservative image-only bearing for the first fresh walking arcs."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from v70_visual_bearing import CAMERA_HORIZONTAL_FOV_RAD


@dataclass(frozen=True)
class StartupTarget:
    yaw: float
    goal_sha256: str
    image_sha256: str
    generation: int
    sequence: int = 0
    anchor: int | None = None

    def can_continue(self, job, anchor: int | None = None) -> bool:
        return (
            job.sequence == self.sequence + 1
            and anchor == self.anchor
            and job.goal_sha256 == self.goal_sha256
            and job.interlock_generation == self.generation
            and job.image_sha256[-1] != self.image_sha256
        )


def taught_turn_limit(guide: dict) -> float | None:
    """Signed steering budget from the same forward segment as the image cue."""
    odometry = guide.get("odometry_progress", {})
    if not (guide.get("enabled") and guide.get("route_intent_trusted")
            and odometry.get("trusted") and guide.get("route_intent_mode") == "future_path_tangent"):
        return None
    if (guide.get("startup_relocalized") or guide.get("junction_landmark_relocalized")
            or guide.get("entry_heading_guard") or guide.get("direction_consistency_clamp")
            or guide.get("route_intent_corridor_frames")):
        return None
    if guide.get("progress_anchor") == 0 and not (
        guide.get("matched_anchor") == 0 and guide.get("progress_match_reason") == "strong_match"
    ):
        return None
    forward = float(guide["route_intent_forward_m"])
    left = float(guide["route_intent_left_m"])
    turn = float(guide["route_intent_yaw_change_rad"])
    direction = guide.get("route_intent_direction")
    if direction not in (-1, 1) or not all(map(math.isfinite, (forward, left, turn))):
        return None
    if forward <= 0 or left * direction < 0 or turn * direction < 0:
        return None
    budget = max(abs(math.atan2(left, forward)), abs(turn))
    return direction * budget if budget >= 0.12 else None


def visual_allows_alignment(visual: dict, *, continuing: bool) -> bool:
    """Never replace confirmed bearings, centered targets, errors or conflicts."""
    reason = visual.get("reason")
    if visual.get("direction") or visual.get("opposing_count"):
        return False
    if not visual.get("valid"):
        return reason in ("insufficient_unique_endpoint_frames", "not_enough_valid_frames")
    # A single lateral vote is not a confirmed bearing. It can corroborate a
    # second observation only. Its sign is checked again before execution.
    return (
        continuing and reason == "insufficient_lateral_consensus"
        and visual.get("consensus_count") == 1
    )


def _match(similarity: np.ndarray) -> dict:
    """Vote with central goal patches, rejecting collapsed or ambiguous matches."""
    side = math.isqrt(len(similarity))
    col = np.arange(side * side) % side
    middle = (side - 1) / 2
    # Use the central half of the image, independent of object category.
    roi = np.abs(np.arange(side) - middle) < side / 4
    src = np.flatnonzero(np.outer(roi, roi))
    scores = similarity[src]
    dst = scores.argmax(axis=1)
    center = float(np.median(col[dst]))
    sign = np.sign(center - middle)
    if not sign:
        return {"valid": False, "reason": "centered"}
    # Require a majority cluster within two patch columns on the 14x14 grid.
    cluster = np.abs(col[dst] - center) <= side / 6
    best = scores[np.arange(len(src)), dst]
    other = scores[:, (col - middle) * sign < 0].max(axis=1)
    reciprocal = similarity.argmax(axis=0)[dst] == src
    shift = float(np.median(col[dst] - col[src])) / side
    valid = bool(
        cluster.mean() >= 0.60
        and np.unique(dst[cluster]).size >= 3
        and np.unique(dst[cluster] // side).size >= 2
        and (cluster & reciprocal).sum() >= 2
        and np.median(best) >= 0.20
        and np.median(best - other) >= 0.05
        and sign * shift >= 0.125
    )
    return {
        "valid": valid, "offset": (center - middle) / side,
        "support": float(cluster.mean()), "shift": shift,
        "reciprocal": int((cluster & reciprocal).sum()),
    }


def startup_bearing(similarities: np.ndarray, *, continuing: bool = False) -> dict:
    """Input is two goal-to-current cosine matrices, original and reflected."""
    if similarities.shape != (2, 196, 196) or not np.isfinite(similarities).all():
        return {"valid": False, "reason": "invalid_features"}
    direct, mirror = map(_match, similarities)
    audit = {"valid": False, "direct": direct, "mirror": mirror}
    if not direct["valid"] or not mirror["valid"]:
        return {**audit, "reason": "weak_matches"}
    x, y = direct["offset"], -mirror["offset"]
    if x * y <= 0 or abs(x - y) > 0.10:
        return {**audit, "reason": "mirror_disagreement"}
    if min(abs(x), abs(y)) < (0.18 if continuing else 0.25):
        return {**audit, "reason": "small_offset"}
    # Image x increases to the right, robot yaw increases to the left.
    return {**audit, "valid": True, "reason": "agreed",
            "bearing_rad": math.atan(-(x + y) * math.tan(CAMERA_HORIZONTAL_FOV_RAD / 2))}


def alignment_yaw(action, cue: dict, *, endpoint_y: float,
                  remaining: float | None, limit: float) -> float | None:
    """Strengthen steering only on an already accepted forward action."""
    if not cue.get("valid"):
        return None
    bearing = float(cue.get("bearing_rad", math.nan))
    x, y, yaw = map(float, action)
    if not all(map(math.isfinite, (x, y, yaw, endpoint_y, bearing, limit))):
        return None
    sign = 1 if bearing > 0 else -1
    if x <= 0:
        return None
    if sign * endpoint_y < -0.06 or sign * y < -0.03 or sign * yaw < -0.08:
        return None
    if remaining is not None:
        if not math.isfinite(remaining) or remaining * bearing <= 0:
            return None
        limit = min(limit, abs(remaining))
    turn = min(limit, abs(bearing))
    if turn <= max(0.08, abs(yaw), abs(math.atan2(y, x))):
        return None
    return sign * turn
