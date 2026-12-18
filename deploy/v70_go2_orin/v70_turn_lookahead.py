"""Bounded pursuit of a visually corroborated bend in an accepted local plan."""

import math

import numpy as np


def lookahead_yaw(
    action, waypoints_m, visual, *, directions, min_offset, tolerance, deadband, limit,
):
    """Return a signed H1 yaw or None. Positive y and yaw point left."""
    if not isinstance(visual, dict) or not visual.get("valid"):
        return None
    sign = visual.get("direction")
    votes = visual.get("consensus_count")
    observed = visual.get("observed_frame_count")
    if (
        sign not in (-1, 1)
        or not isinstance(votes, int) or not isinstance(observed, int)
        or not 2 <= votes <= observed or 2 * votes <= observed
        or visual.get("opposing_count") != 0
        or any(d and d != sign for d in directions)
    ):
        return None
    try:
        offset = 0.5 - float(visual.get("center_x_norm"))
        points = np.asarray(waypoints_m, dtype=float)
        x, y, yaw = map(float, action)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not all(map(math.isfinite, (x, y, yaw, offset, tolerance, deadband, limit)))
        or not min_offset <= sign * offset <= 0.5
        or not 0 < tolerance < limit or not 0 <= deadband < limit or x <= 0
        or max(abs(yaw), abs(math.atan2(y, x))) > tolerance
        or points.shape != (4, 2) or not np.isfinite(points).all()
        or not np.allclose(points[0], (x, y), atol=1e-4)
        or not (np.diff(points[:, 0]) > 0).all()
    ):
        return None

    # Ignore sub-tolerance jitter, but never cut across a planned counterturn.
    lateral = sign * points[:, 1]
    if not (
        lateral[1] >= -points[1, 0] * math.tan(tolerance)
        and max(0.0, lateral[1]) < lateral[2] < lateral[3]
        and math.atan2(lateral[3], points[3, 0]) >= 2 * tolerance
    ):
        return None
    # Pure pursuit curvature, applied over just the original first step.
    curvature = 2.0 * lateral[3] / float(points[3] @ points[3])
    turn = min(limit, math.hypot(x, y) * curvature)
    return float(sign * turn) if turn > max(tolerance, deadband) else None


def model_bearing_yaw(action, cue, visual, *, endpoint_y, direction, directions, limit):
    """Require agreement of the tracked target, both patch views and the H4 endpoint."""
    from v70_startup_alignment import alignment_yaw

    if not (cue.get("valid") and visual.get("valid") and direction in (-1, 1)):
        return None
    if (
        visual.get("direction") != direction or visual.get("opposing_count") != 0
        or any(d and d != direction for d in directions)
        or not direction * endpoint_y >= 0.06
    ):
        return None
    votes = visual.get("consensus_count")
    observed = visual.get("observed_frame_count")
    if not (
        isinstance(votes, int) and isinstance(observed, int)
        and 2 <= votes <= observed and 2 * votes > observed
    ):
        return None
    # Do not amplify the camera measurement to the usually larger patch offset.
    bearing = visual.get("bearing_rad")
    if "bearing_rad" not in visual:
        # Generic homography votes carry pose-corrected per-frame bearings.
        # Aggregate only the matching side, never infer scale from patches.
        angles = [f.get("bearing_rad") for f in visual.get("frames", ())
                  if f.get("valid") and f.get("direction") == direction]
        if len(angles) != votes or not all(
                isinstance(a, (int, float)) and math.isfinite(a) and direction * a > 0
                for a in angles):
            return None
        bearing = float(np.median(angles))
    if not isinstance(bearing, (int, float)) or not math.isfinite(bearing):
        return None
    if direction * bearing <= 0 or direction * float(cue.get("bearing_rad", 0)) <= 0:
        return None
    return alignment_yaw(action, cue, endpoint_y=endpoint_y, remaining=bearing, limit=limit)
