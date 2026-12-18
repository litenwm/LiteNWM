"""Compare shifting a bend toward the first stride against keeping its timing."""

import math
from types import SimpleNamespace

import numpy as np


def candidates(actions, request):
    """Return original and earlier-steering probes, never executable actions."""
    a = np.asarray(actions, dtype=float)
    if a.shape != (4, 3) or not np.isfinite(a).all() or not math.isfinite(request):
        return None
    lengths = np.hypot(a[:, 0], a[:, 1])
    if (a[:, 0] <= 0).any() or not np.allclose(
        np.arctan2(a[:, 1], a[:, 0]), a[:, 2], atol=1e-4
    ):
        return None
    side = np.sign(request)
    y = a[:, 2] * side
    extra = abs(request) - y[0]
    pool = np.clip(y[1:], 0, None)
    if not 0 < extra <= pool.sum():
        return None
    # Preserve stride lengths, total yaw, and any later reverse turns.
    z = y.copy()
    z[0] += extra
    z[1:] -= pool * (extra / pool.sum())
    z *= side
    early = np.stack((lengths * np.cos(z), lengths * np.sin(z), z), axis=1)
    return np.stack((a, early)).astype(np.float32)


def vote(planner, states, actions, request):
    from v70_ltwm_direction import predict

    controls = candidates(actions, request)
    if controls is None:
        return {"decision": "unavailable"}
    options = [SimpleNamespace(view=0, actions=v) for v in controls]
    d = predict(planner, states, options)
    if d.shape != (2, 3, 2, 4) or not np.isfinite(d).all():
        return {"decision": "unavailable"}
    # Positive means the unmodified plan projects closer to the goal.
    diff = (d[:, :, 1] - d[:, :, 0]).astype(float)
    per_member = diff.mean(-1)
    later = (per_member > 0).sum(1)
    sooner = (per_member < 0).sum(1)
    decision = "split"
    if min(sooner) >= 2:
        decision = "early"
    elif min(later) >= 2:
        decision = "later"
    return dict(decision=decision, late_votes=later.tolist(),
                early_votes=sooner.tolist(), mean=float(per_member.mean()),
                per_step=diff.mean((0, 1)).tolist(), diff=diff.tolist())


def assess(planner, job, result, goal, cfg, spacing, limit):
    """Probe on the planning thread. Actual control still rechecks every gate."""
    import torch
    from PIL import ImageOps
    from v70_curve_tracking import curve_request

    if (job.motion_prefetch or job.settle_prefetch or job.visual_recheck_only
            or job.operator_visual_hint or job.operator_direction_prior
            or job.prior_bend is None or result.get("abstained", True)):
        return None
    pose = job.snapshot_pose
    actions = np.asarray(result["selected_actions_h4"])
    if actions.shape != (4, 3):
        return None
    _, request = curve_request(
        job.prior_bend,
        key=(job.route_index, job.goal_sha256, job.interlock_generation),
        sequence=job.sequence, image=job.image_sha256[-1],
        pose=(pose.x, pose.y, pose.yaw), action=actions[0],
        points=np.asarray(result["selected_waypoints"]) * spacing,
        directions=(), deadband=cfg.drive_steering_deadband_rad, limit=limit,
        tolerance=cfg.turn_tolerance_rad, common_arc=True,
        metrics=(float(result["dino"]["current_goal_cosine_distance"]),
                 float(result["nomad"]["temporal_distance"])),
    )
    if request is None or candidates(actions, request) is None:
        return None
    with torch.inference_mode():
        states = [
            dict(dino=planner.encode_dino(job.observations, goal)),
            dict(dino=planner.encode_dino(
                [ImageOps.mirror(i) for i in job.observations],
                ImageOps.mirror(goal),
            )),
        ]
        return dict(request=request, **vote(planner, states, actions, request))


def supports(probe, yaw, tolerance):
    """Reject a missing vote, disagreement, or material drift since capture."""
    if not probe or probe.get("decision") != "early":
        return False
    checked = probe.get("request", 0.)
    return checked * yaw > 0 and abs(checked - yaw) <= tolerance
