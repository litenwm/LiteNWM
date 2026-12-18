"""Re-rank existing safe same-side turns without a second neural network pass."""
import time
import numpy as np
from v70_ltwm_direction import Option, comparable_lengths, arc_envelope


def refine(result, cfg, spacing, lateral):
    start = time.perf_counter()
    info = {"changed": False}
    try:
        choice = _select(result, cfg, spacing, lateral, info)
    except (KeyError, IndexError, TypeError, ValueError, StopIteration, FloatingPointError) as exc:
        info.update(reason="invalid_pool", error=type(exc).__name__)
        choice = None
    info["ms"] = (time.perf_counter() - start) * 1000.
    return choice, info


def _select(result, cfg, spacing, lateral, info):
    def keep(reason):
        info["reason"] = reason
        return None

    if result.get("abstained", True) or cfg is None or not cfg.continuous_forward_arc:
        return keep("no_turn_plan")
    if result.get("route_intent_direction") or result.get("strict_route_intent"):
        return keep("directional")
    r, idx = int(result["archive_source_round"]), int(result["archive_source_candidate"])
    if not 0 < idx < 17:
        return keep("reserved")
    if r == -1:
        pool = result["fixed"]
    elif (result.get("support_recovery") or {}).get("selected"):
        pool = result["support_recovery"]["evaluation"]
    else:
        pool = next(item["evaluation"] for item in result["rounds"] if item["iteration"] == r)
    points = np.asarray(pool["candidates"])[0]
    actions = np.asarray(pool["actions_h4"])[0]
    features = np.asarray(pool["raw_ltwm_features"])[0]
    energy = np.asarray(pool["energy"])[0]
    if (points.shape != (17,4,2) or actions.shape != (17,4,3)
            or features.shape != (17,112) or energy.shape != (17,)):
        return keep("shape")
    if (not np.array_equal(result["selected_actions_h4"], actions[idx])
            or not np.array_equal(result["selected_waypoints"], points[idx])
            or float(energy[idx]) != float(result["archive_energy"])):
        return keep("archive_mismatch")
    allowed = np.ones(17, dtype=bool)
    for field in ("planning_safe", "valid", "safe", "majority_support"):
        x = np.asarray(pool[field])
        if x.shape != (1,17) or x.dtype != np.bool_:
            return keep("bad_mask")
        allowed &= x[0]
    allowed[0] = False
    allowed &= (np.isfinite(energy) & np.isfinite(points).all(axis=(1,2))
                & np.isfinite(actions).all(axis=(1,2)) & np.isfinite(features).all(axis=1))
    if not allowed[idx]:
        return keep("unsupported")
    y = points[:, -1, 1] * spacing
    if abs(y[idx]) < lateral or points[idx,-1,0] <= 0:
        return keep("center")
    side = int(np.sign(y[idx]))
    # A coherent turn is allowed to start later; never amplify a reversal.
    if np.any(side * actions[idx,:2,2] < -cfg.turn_tolerance_rad):
        return keep("reversal")
    options = [Option(0, int(i), side, float(energy[i]), points[i], actions[i])
               for i in [idx] + list(np.flatnonzero(allowed & (side*y >= lateral)
                   & (np.arange(17) != idx) & (points[:,-1,0] > 0)
                   & (side*actions[:,0,2] > cfg.turn_tolerance_rad)
                   & (side*actions[:,1,2] >= -cfg.turn_tolerance_rad)))]
    info.update(incumbent=idx, same_side=len(options), yaw=float(actions[idx,0,2]))
    if len(options) == 1:
        return keep("no_alternative")
    _, comparable = comparable_lengths(options)
    # First block is the ensemble mean of the 28 named latent statistics.
    # Compare the executable prefix and terminal frame, both in cosine and NMSE.
    metrics = features[:,:8].astype(np.float64).reshape(17,2,4)
    score = np.concatenate((metrics[:,:,:2].mean(axis=2), metrics[:,:,3]), axis=1)
    winners = []
    for c, ok in zip(options[1:], comparable[1:]):
        if not ok or not np.all(score[c.index] < score[idx]):
            continue
        check = arc_envelope(c, cfg)
        if check and check["compatible"]:
            winners.append(c)
    if not winners:
        return keep("no_dominance")
    c = min(winners, key=lambda c: c.energy)
    selected = dict(result, archive_source_candidate=c.index, archive_energy=c.energy,
                    archive_candidate_waypoint_units=c.points.copy(),
                    selected_waypoints=c.points.copy(),
                    diagnostic_selected_actions_h4=c.actions.copy(),
                    selected_actions_h4=c.actions.copy(), selected_first_action=c.actions[0].copy())
    selected["reference_intent_guard"] = dict(result["reference_intent_guard"],
                                               selected_endpoint_y_m=float(y[c.index]))
    if result.get("directional_recovery"):
        selected["directional_recovery"] = dict(result["directional_recovery"],
            branch_selected_energy=c.energy, branch_selected_endpoint_y_m=float(y[c.index]))
    info.update(reason="prefix_and_goal", changed=True, candidate=c.index,
                new_yaw=float(c.actions[0,2]), before=score[idx].tolist(),
                after=score[c.index].tolist(), original_energy=float(energy[idx]))
    return selected
