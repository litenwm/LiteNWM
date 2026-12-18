"""Review a new independently gated alternative after a blocked drive."""
import math
import numpy as np


def departure(points, distance, deadband):
    """A straight stride must clear the side obstruction without closing on it."""
    if (points is None or points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.isfinite(points).all() or not 0 < distance <= .38
            or not 0 < deadband <= .07):
        return False
    x, y = points.T
    radius = np.hypot(x, y)
    inside = radius < .48
    reserve = distance * math.sin(deadband)
    # Also enforce lateral reserve beside the rear of the body.
    if not inside.any() or np.any(np.abs(y[inside]) <= .32 + reserve):
        return False
    # Keep the full forward corridor clear through the predicted endpoint.
    if np.any((x >= 0.) & (x < .65 + distance) & (np.abs(y) <= .32)):
        return False
    end = np.hypot(x-distance, y)
    swept = np.hypot(x-np.clip(x, 0., distance), y)
    # The bridge evaluates straight and rotating motion independently.
    # Require lateral reserve for tracking error, and strictly increase
    # the closest distance. Never substitute a command at the bridge.
    return bool(swept.min() > .32 + reserve and end.min() > radius.min() + reserve)


def alternative(result, points, current, cfg):
    """Only take H1 of an actual model proposal within the steering deadband."""
    if (not cfg.continuous_forward_arc or result.get("abstained", True)
            or not result.get("live_execution_gate_filter_enabled")
            or result.get("fixed_pool_lateral_execution_authorized")
            or (result.get("directional_recovery") or {}).get("selected")
            or result.get("route_intent_direction") or result.get("strict_route_intent")):
        return None
    dead = cfg.drive_steering_deadband_rad
    if not np.isfinite(current).all() or current[0] <= 0 or abs(current[2]) <= dead:
        return None
    mirror = (result.get("mirror_consensus") or {}).get("source")
    if mirror not in ("direct", "mirrored"):
        return None
    pools = [result.get("fixed")] + [r.get("evaluation") for r in result.get("rounds", [])]
    best = None
    for branch, pool in enumerate(pools):
        if not isinstance(pool, dict) or not all(k in pool for k in (
                "actions_h4", "valid", "safe", "planning_safe", "energy")):
            continue
        actions = np.asarray(pool["actions_h4"])
        if actions.ndim != 4 or actions.shape[0] != 1 or actions.shape[2:] != (4, 3):
            continue
        if any(np.shape(pool[k]) != actions.shape[:2] for k in ("valid","safe","planning_safe","energy")):
            continue
        for j in range(1, actions.shape[1]):
            if not all(pool[k][0,j] == 1 for k in ("valid","safe","planning_safe")):
                continue
            energy = float(pool["energy"][0,j])
            a = actions[0,j,0].astype(np.float32, copy=True)
            if mirror == "mirrored":
                a[1:] *= -1
            distance = math.hypot(*a[:2])
            if (not np.isfinite(actions[0,j]).all() or not math.isfinite(energy)
                    or a[0] <= cfg.drive_tolerance_m or distance > cfg.max_action_distance_m
                    or abs(a[2]) > dead or abs(math.atan2(a[1],a[0])) > dead
                    or not departure(points, distance, dead)):
                continue
            if best is None or energy < best[1]["energy"]:
                best = a.reshape(1,3), dict(energy=energy, pool=branch, slot=j, source=mirror)
    return best
