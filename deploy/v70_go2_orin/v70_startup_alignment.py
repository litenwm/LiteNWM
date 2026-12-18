"""Conservative image-only bearing for the first fresh walking arcs."""
from __future__ import annotations

from dataclasses import dataclass
import math

from v70_visual_bearing import patch_bearing as startup_bearing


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
    if (guide.get("startup_relocalized")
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
