"""Optional stationary turn comparison. All proposals go through K17 inference."""
import time
import numpy as np
from v70_turn_strength import refine


def population(points, spacing, tolerance, lateral):
    """Spread an already planned turn over equal arc lengths; retain total yaw."""
    p = np.asarray(points, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all() or not (spacing > 0 and tolerance > 0):
        return None
    if abs(p[-1,1])*spacing < lateral:
        return None
    sign = np.sign(p[-1,1])
    segments = np.diff(p, axis=0, prepend=np.zeros((1,2)))
    if not np.all(segments[:,0] > 0):
        return None
    heading = np.arctan2(segments[:,1], segments[:,0])
    turns = sign * np.diff(heading, prepend=0.)
    length = np.linalg.norm(segments, axis=1)
    if abs(heading[0]) > tolerance or (turns < -tolerance).any():
        return None
    constant = heading[-1] * np.cumsum(length) / length.sum()
    if sign * constant[0] <= tolerance:
        return None
    alpha = np.linspace(0., 1., 16)[:,None]
    bend = (1-alpha) * heading + alpha * constant
    curves = np.stack((length*np.cos(bend),length*np.sin(bend)),axis=-1).cumsum(axis=1)
    curves[0] = p
    return curves.astype(np.float32)


def steering_mask(first, cfg):
    # The non-steering baseline must remain in its original slot. Filter
    # challengers only, without changing the steering controller or its limits.
    yaw = np.asarray(first)[..., 2]
    mask = np.abs(yaw) > max(cfg.turn_tolerance_rad, cfg.drive_steering_deadband_rad)
    mask[:, :2] = True
    return mask


def compare_arcs(planner, native, poses, cfg):
    from v70_persistent_planner_fast import (
        SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M as lateral,
        FAST_PATH_VISUAL_LATERAL_FIRST_DY_M as dy_limit,
        FAST_PATH_VISUAL_LATERAL_FIRST_DYAW_RAD as yaw_limit,
        reference_intent_guard)
    info = dict(changed=False, extra_batch=False, reason="ineligible")
    if (native.get("abstained",True) or native.get("route_intent_direction")
            or native.get("strict_route_intent") or not cfg.continuous_forward_arc
            or not native.get("live_execution_gate_filter_enabled")
            or native.get("fixed_pool_lateral_execution_authorized")
            or (native.get("directional_recovery") or {}).get("selected")):
        return None, info
    candidates = population(native["selected_waypoints"], SPACING_M,
                            cfg.turn_tolerance_rad, lateral)
    if candidates is None:
        info.update(reason="no_delayed_bend")
        return None, info
    start = time.perf_counter()
    candidates = np.concatenate((native["base_candidates"][:,:1], candidates[None]),axis=1)
    d = native["dino"]
    ref = native["reference_nomad_x16"]
    pool = planner._evaluate_pool(candidates=candidates, reference=ref, poses=list(poses),
                                  history=d["history_latent_tensor"], goal=d["goal_latent_tensor"],
                                  state_static=np.asarray(d["static_features"],dtype=np.float32))
    # No route or visual authorization is inherited. Require both the original
    # live execution bounds and the learned / physical admission tests.
    safe, _ = reference_intent_guard(ref, candidates, pool["safe"], spacing_m=SPACING_M,
                                     enabled=planner.enable_reference_intent_guard)
    first = pool["actions_h4"][:,:,0]
    large = (np.abs(first[:,:,1]) >= dy_limit) | (np.abs(first[:,:,2]) >= yaw_limit)
    lateral_action = np.abs(candidates[:,:,-1,1] * np.float32(SPACING_M)) >= lateral
    pool["planning_safe"] = safe & ~(large & lateral_action) & steering_mask(first, cfg)
    # Slot zero stays the NoMaD reference. Slot one must reproduce the original
    # action exactly and qualify again in this batch before any alternative wins.
    trial = dict(native, archive_source_round=-1, archive_source_candidate=1,
                 archive_energy=float(pool["energy"][0,1]), fixed=pool)
    chosen, info = refine(trial, cfg, SPACING_M, lateral)
    info.update(extra_batch=True, elapsed_ms=1000*(time.perf_counter()-start),
                admitted=int(pool["planning_safe"][0,2:].sum()),
                source_round=native["archive_source_round"],
                source_index=native["archive_source_candidate"])
    if chosen is None:
        return None, info
    chosen.update(fixed=native["fixed"], archive_source_round=-3, arc_comparison=pool)
    return chosen, info
