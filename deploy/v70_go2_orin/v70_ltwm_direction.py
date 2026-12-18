"""Compare already admitted directional alternatives in both observation frames."""
from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class Option:
    view: int
    index: int
    sector: int
    energy: float
    points: np.ndarray
    actions: np.ndarray


def representatives(results, spacing, lateral):
    """Only use the winning archive round from each view, excluding slot zero."""
    sectors = {}
    for view, result in enumerate(results):
        if result.get("abstained", True):
            continue
        rnd = result["archive_source_round"]
        if rnd == -1:
            pool = result["fixed"]
        elif (result.get("support_recovery") or {}).get("selected"):
            pool = result["support_recovery"]["evaluation"]
        else:
            pool = next(r["evaluation"] for r in result["rounds"] if r["iteration"] == rnd)
        valid = pool["planning_safe"][0] & pool["safe"][0] & pool["valid"][0]
        for i in np.flatnonzero(valid):
            if not i:
                continue
            energy = float(pool["energy"][0, i])
            points = pool["candidates"][0, i]
            actions = pool["actions_h4"][0, i]
            if not (np.isfinite(energy) and np.isfinite(points).all() and np.isfinite(actions).all()):
                continue
            y = float(points[-1, 1]) * spacing * (1 - 2 * view)
            side = int(np.sign(y)) if abs(y) >= lateral else 0
            if side not in sectors or energy < sectors[side].energy:
                sectors[side] = Option(view, int(i), side, energy, points, actions)
    return sorted(sectors.values(), key=lambda item: item.energy)


def vote(distances):
    """Inputs are [view, member, option, step] cosine distances, incumbent first."""
    d = np.asarray(distances, dtype=np.float64)
    if (d.ndim != 4 or d.shape[0] != 2 or d.shape[1] < 3 or d.shape[2] < 2
            or d.shape[3] != 4 or not np.isfinite(d).all()):
        return 0
    # Require the same winner on average and at the endpoint, in each view
    # and for each world model averaged across views. Ties keep the incumbent.
    measures = np.stack((d.mean(axis=-1), d[..., -1]))
    votes = np.concatenate((measures.mean(axis=1), measures.mean(axis=2)), axis=1)
    winner = int(votes[0, 0].argmin())
    if not winner:
        return 0
    others = np.delete(votes, winner, axis=-1)
    if np.all(votes[..., winner] < others.min(axis=-1)):
        return winner
    return 0


def predict(planner, results, options):
    """Keep fixed-shape engines on their native per-view inference path."""
    if planner.ltwm_backend != "pytorch_bf16" or len(results) != 2:
        return _predict_sequential(planner, results, options)
    import torch
    with torch.inference_mode():
        # Each option is in its source camera frame. First canonicalize it,
        # then create the corresponding input for the other view.
        physical = np.stack([c.actions * (1, 1 - 2*c.view, 1 - 2*c.view)
                             for c in options])
        paired = np.stack((physical, physical * (1, -1, -1)))
        actions = torch.as_tensor(paired, device=planner.device, dtype=torch.float32)
        history = torch.cat([r["dino"]["history_latent_tensor"] for r in results], dim=0)
        goals = torch.cat([r["dino"]["goal_latent_tensor"] for r in results], dim=0)
        targets = goals.flatten(-2)[:, None, None]
        distances = []
        for member in planner.ltwm_members:
            with torch.autocast(device_type=planner.device.type, dtype=torch.bfloat16,
                                enabled=planner.device.type == "cuda"):
                tokens = member["wm"](history, actions)["predicted_tokens"]
            if tokens.shape[:3] != (2, len(options), 4):
                raise ValueError("unexpected LTWM paired-view or candidate shape")
            similarity = torch.cosine_similarity(tokens.float().flatten(-2), targets, dim=-1)
            distances.append(1. - similarity)
        # [view, member, candidate, horizon] is the existing vote contract.
        return torch.stack(distances, dim=1).cpu().numpy()


def _predict_sequential(planner, results, options):
    """Score exactly the same physical actions under each view's history and goal."""
    import torch
    with torch.inference_mode():
        output = []
        actions = np.stack([c.actions * (1, 1 - 2*c.view, 1 - 2*c.view) for c in options])
        # The deployed TensorRT models use the fixed 17-slot candidate shape.
        if planner.ltwm_backend.startswith("tensorrt"):
            actions = np.pad(actions, ((0, 17-len(actions)), (0, 0), (0, 0)), mode="edge")
        for v, result in enumerate(results):
            batch = torch.as_tensor(actions * (1, 1 - 2*v, 1 - 2*v),
                                    dtype=torch.float32, device=planner.device)[None]
            history = result["dino"]["history_latent_tensor"]
            goal = result["dino"]["goal_latent_tensor"].flatten(-2)[:, None, None]
            members = []
            for member in planner.ltwm_members:
                with torch.autocast(device_type=planner.device.type, dtype=torch.bfloat16,
                                    enabled=planner.device.type == "cuda"):
                    pred = member["wm"](history, batch)["predicted_tokens"]
                latent = pred[:, :len(options)].float().flatten(-2)
                members.append(1. - torch.cosine_similarity(latent, goal, dim=-1)[0])
            output.append(torch.stack(members))
        return torch.stack(output).cpu().numpy()


def comparable_lengths(options):
    """Allow at most one average stride of discrepancy over the common horizon."""
    lengths = np.array([np.linalg.norm(c.actions[:, :2], axis=1).sum() for c in options])
    steps = len(options[0].actions)
    allowed = ((lengths > 0) & (lengths[0] > 0)
               & (np.abs(lengths - lengths[0]) * steps <= (lengths + lengths[0]) / 2))
    return lengths, allowed


def arc_envelope(option, cfg):
    """Bound the endpoint bearing in the follower's discrete forward-arc model.

    For each stride use the same yaw cap as the production arc fit. While
    cumulative caps are below pi/2, turning to the same side at every cap
    maximizes absolute lateral displacement and minimizes forward progress.
    This is a necessary check in the model, not a physical tracking guarantee.
    """
    from v70_closed_loop_core import fit_action_to_continuous_arc
    if cfg is None or not cfg.continuous_forward_arc:
        return None
    a = np.asarray(option.actions)
    endpoint = np.asarray(option.points)[-1]
    if (a.shape != (4, 3) or not np.isfinite(a).all() or not np.isfinite(endpoint).all()
            or endpoint[0] <= 0):
        return None
    bounds = []
    for step in a:
        _, fit = fit_action_to_continuous_arc(
            step, continuous_arc_max_vx=cfg.continuous_forward_arc_max_vx,
            continuous_arc_min_wz=cfg.drive_min_wz,
            continuous_arc_turn_tolerance_rad=cfg.turn_tolerance_rad,
            continuous_arc_drive_tolerance_m=cfg.drive_tolerance_m,
            maximum_distance_m=cfg.max_action_distance_m,
            maximum_abs_yaw_rad=cfg.continuous_forward_arc_max_yaw_rad)
        bounds.append((fit["output_distance_m"], fit["max_feasible_abs_yaw_rad"]))
    lengths, caps = np.asarray(bounds).T
    angle = caps.cumsum()
    if angle[-1] >= np.pi / 2 or lengths.sum() <= 0:
        return None
    limit = np.arctan2(lengths @ np.sin(angle), lengths @ np.cos(angle))
    demand = abs(np.arctan2(float(endpoint[1]), float(endpoint[0])))
    return dict(limit_rad=float(limit), demand_rad=float(demand),
                compatible=bool(demand <= limit))


def compare(planner, results, audit, spacing, lateral, direction_config=None):
    """Return a native-frame replacement and view index, or retain the archive."""
    started = time.perf_counter()
    options = representatives(results, spacing, lateral)
    meta = dict(changed=False, sectors=[c.sector for c in options],
                energies=[c.energy for c in options], sources=[[c.view, c.index] for c in options])
    audit["ltwm_direction"] = meta
    if len(options) < 2:
        meta["reason"] = "single_sector"
        return None
    first = options[0]
    view = int(audit["source"] == "mirrored")
    if (first.view != view or first.index != results[view]["archive_source_candidate"]
            or first.energy != results[view]["archive_energy"]):
        meta["reason"] = "archive_mismatch"
        return None
    lengths, comparable = comparable_lengths(options)
    meta["lengths_m"] = lengths.tolist()
    if not comparable[1:].any():
        meta["reason"] = "length_mismatch"
        return None
    checks = [None] + [arc_envelope(c, direction_config) if ok else None
                       for c, ok in zip(options[1:], comparable[1:])]
    meta["arc_envelopes"] = checks
    if not any(item and item["compatible"] for item in checks[1:]):
        meta["reason"] = "arc_envelope"
        return None
    d = predict(planner, results, options)
    choice = vote(d)
    meta.update(reason="consensus" if choice else "retain", choice=choice,
                elapsed_ms=1000 * (time.perf_counter() - started))
    if np.isfinite(d).all():
        meta.update(mean=d.mean(axis=(0, 1, 3)).tolist(), terminal=d[..., -1].mean(axis=(0, 1)).tolist())
    if not choice:
        return None
    if not comparable[choice]:
        meta.update(reason="length_mismatch", rejected_choice=choice, choice=0)
        return None
    if not (checks[choice] and checks[choice]["compatible"]):
        meta.update(reason="arc_envelope", rejected_choice=choice, choice=0)
        return None
    candidate = options[choice]
    native = results[candidate.view]
    selected = dict(native, archive_source_candidate=candidate.index, archive_energy=candidate.energy,
                    archive_candidate_waypoint_units=candidate.points.copy(),
                    selected_waypoints=candidate.points.copy(),
                    diagnostic_selected_actions_h4=candidate.actions.copy(),
                    selected_actions_h4=candidate.actions.copy(),
                    selected_first_action=candidate.actions[0].copy())
    y = float(candidate.points[-1, 1]) * spacing
    selected["reference_intent_guard"] = dict(native["reference_intent_guard"], selected_endpoint_y_m=y)
    branch = native.get("directional_recovery")
    if branch:
        selected["directional_recovery"] = dict(branch, branch_selected_energy=candidate.energy,
                                                 branch_selected_endpoint_y_m=y)
    meta.update(changed=True, previous_source=audit["source"])
    audit["source"] = "mirrored" if candidate.view else "direct"
    return selected, candidate.view
