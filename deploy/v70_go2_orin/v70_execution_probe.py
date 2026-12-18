"""Re-rank already authorized turns using predicted motion before replanning."""
import math
import time
import numpy as np

from gait_command_shaping import shape_forward_gait_entry
from v70_closed_loop_core import (ActionFollower, Pose2D, fit_action_to_continuous_arc,
    gated_h2_execution_prefix, should_continue_prefix_without_settle)


def project(actions, cfg, window_s, gain, gates, dt=.05, *, distance_knots=False):
    """Run the production follower from rest at a fresh observation.

    The current plan's latency causes zero displacement. Forecast a common
    next-plan latency from the first command. If a fresh frame is required,
    this deadline is conservative. Do not extend a completed prefix.
    """
    if not (.2 <= window_s <= 12 and 0 < gain <= 2):
        raise ValueError('invalid execution calibration')
    prefix, audit = gated_h2_execution_prefix(
        actions, enabled=True, approach_mode=False, max_total_distance_m=gates[0],
        max_total_abs_yaw_rad=gates[1], max_internal_bearing_change_rad=gates[2])
    steps = []
    for a in (prefix if audit.get('active') else actions[:1]):
        fit, _ = fit_action_to_continuous_arc(
            a, continuous_arc_max_vx=cfg.continuous_forward_arc_max_vx,
            continuous_arc_min_wz=cfg.drive_min_wz,
            continuous_arc_turn_tolerance_rad=cfg.turn_tolerance_rad,
            continuous_arc_drive_tolerance_m=cfg.drive_tolerance_m,
            maximum_distance_m=cfg.max_action_distance_m,
            maximum_abs_yaw_rad=cfg.continuous_forward_arc_max_yaw_rad)
        if not np.allclose(fit, a, rtol=0, atol=1e-6):
            if not steps:
                steps.append(fit)
            break
        steps.append(a)
    f = ActionFollower(cfg)
    n = int(round(window_s/dt))
    poses = np.zeros((n+1, 3))
    x = y = h = vx = wz = 0.
    i = 0
    if f.start(steps[0], Pose2D(0.,0.,0.,0.), 0.).fault:
        return None
    for k in range(n):
        now = k*dt
        # Nine-sample odometry median at 150 Hz. On a monotone arc the
        # median is the fifth most recent pose, interpolated at its timestamp.
        delay = (4. + (k*dt*150.) % 1.) / 150.
        obs = poses[k] if not k else poses[k]+min(1.,delay/dt)*(poses[k-1]-poses[k])
        pose = Pose2D(now,*obs)
        cmd = f.update(pose, now, interlock_allows_motion=True)
        if should_continue_prefix_without_settle(
                cmd, pending_actions=len(steps)-1-i, interlock_allows_motion=True,
                approach_mode=False):
            i += 1
            f.reset("continuous_prefix_handoff")
            if f.start(steps[i], pose, now).fault:
                return None
            cmd = f.update(pose, now, interlock_allows_motion=True)
        if cmd.fault or cmd.replan_required:
            return None
        if cmd.complete or not cmd.enable_motion:
            poses[k+1:] = (x,y,h)
            break
        # The real bridge remains authoritative. Predict only clear-path
        # velocity slew, without querying a simulated map or future cloud.
        vx = shape_forward_gait_entry(current_vx=vx,target_vx=min(.30,cmd.vx),
                max_change=.75*dt,minimum_entry_vx=0.,epsilon=1.e-6)
        target = min(.35, max(-.35, cmd.wz))
        wz += min(dt,max(-dt,target-wz))
        x += dt*gain*vx*math.cos(h+wz*dt/2)
        y += dt*gain*vx*math.sin(h+wz*dt/2)
        h += wz*dt
        poses[k+1] = (x,y,h)
    if distance_knots:
        # LTWM was trained with spatial strides. Reparameterize the actual
        # follower trace within the same time window; never extrapolate.
        knots = sample_travel(poses)
        if knots is None:
            return None
    else:
        knots = poses[np.rint(np.linspace(0,n,5)).astype(int)]
    rel = np.diff(knots,axis=0)
    c,s = np.cos(knots[:-1,2]), np.sin(knots[:-1,2])
    out = np.stack((c*rel[:,0]+s*rel[:,1], -s*rel[:,0]+c*rel[:,1], rel[:,2]),1)
    return out.astype(np.float32), i+1


def canonical(physical, valid):
    """Share a forecast across indistinguishable prefixes only."""
    ids = np.arange(len(valid))
    for j in np.flatnonzero(valid):
        for i in range(1,j):
            if valid[i] and ids[i] == i and np.linalg.norm(
                    physical[j].astype(float)-physical[i]) <= 1.e-6:
                ids[j] = i
                break
    return ids


def select(winner, options, physical, scores, supported):
    """Change amplitude only on bilateral improvement over the selected arc."""
    if not supported[winner] or not np.isfinite(scores).all():
        return winner
    mean = scores.mean(-1)
    keep = [winner]
    for j in options:
        if (not supported[j] or (j < 10) != (winner < 10)
                or np.allclose(physical[j], physical[winner], atol=1e-6, rtol=0)):
            continue
        if (mean[:,j] < mean[:,winner]).all():
            keep.append(j)
    return min(keep, key=lambda j: mean[:,j,1].mean())


def forecast_support(physical, valid, stats):
    """CPU gate matching the two-view ensemble before any extra WM call."""
    from planning.trajectory_constraints import evaluate_trajectory_constraints
    import torch
    if len(stats) != 3:
        raise ValueError('expected the same three LTWM ensemble members')
    ok = valid.copy()
    ids = canonical(physical, valid)
    for sign in (1, -1):
        actions = torch.from_numpy((physical*np.array([1,sign,sign],np.float32))[None])
        votes = np.zeros(len(valid), np.int32)
        for stat in stats:
            votes += evaluate_trajectory_constraints(
                actions, stat, parent_actions=actions).valid[0].cpu().numpy()
        ok &= votes[ids] >= 2
    return ok


def distinct_supported(x, allowed, options, winner):
    return bool(allowed[winner] and any(
        allowed[j] and not np.allclose(x[j],x[winner],atol=1e-6,rtol=0)
        for j in options))


def rerank(planner, states, cfg, settings, winner, options, actions, cost):
    from v70_persistent_planner_fast import cem
    start = time.perf_counter()
    lag, gain, *gates = settings
    # Same-sign options already passed nominal two-view contrast, support,
    # scorer, adjacent-magnitude and direction checks. Keep nominal H4 for
    # ties between two durations that yield the same executable prefix.
    options = [j for j in options if (j < 10)==(winner < 10)]
    options.sort(key=lambda j: float(cost[:,j,1].mean()))
    info = dict(initial=winner, options=options, lag=lag, gain=gain, batches=0)
    if winner not in options or len(options) < 2:
        return winner, dict(info, reason='no_alternative')
    x = np.zeros_like(actions)
    valid = np.zeros(17,bool)
    count = {}
    for j in range(1,17):
        item = project(actions[j], cfg, lag, gain, gates)
        if item is not None:
            x[j], count[str(j)] = item
            valid[j] = True
    info.update(predicted=x.tolist(), steps=count)
    if not valid[winner] or not any(valid[j] and not np.allclose(
            x[j],x[winner],rtol=0,atol=1e-6) for j in options):
        return winner, dict(info, reason='same_or_invalid')
    # Slot zero is reserved. Never put a duplicate of the winner there:
    # the ensemble rejects later duplicates. Invalid rows stay stationary.
    members = canonical(x,valid)
    allowed = forecast_support(x,valid,[m['support'] for m in planner.ltwm_members])
    if not distinct_supported(x,allowed,options,winner):
        return winner, dict(info, reason='no_supported_pair',
                            supported=np.flatnonzero(allowed).tolist(),
                            elapsed_ms=1000*(time.perf_counter()-start))
    # Separate K17 probe. The original selector, safety labels, trajectory
    # and support thresholds remain those of the nominal physical command.
    scores = []
    supported = valid.copy()
    for state, sign in zip(states,(1,-1)):
        d = state['dino']
        q = cem.compute_ltwm_features(
            (x*np.array([1,sign,sign],np.float32))[None],
            d['history_latent_tensor'], d['goal_latent_tensor'],
            planner.ltwm_members, planner.device)
        scores.append(q['raw_ltwm_features'][0,:,:8].reshape(17,2,4))
        supported &= q['majority_support'][0]
    scores = np.asarray(scores,dtype=float)
    supported = supported[members] & valid
    scores = scores[:,members]
    chosen = select(winner,options,x,scores,supported)
    info.update(batches=2, supported=np.flatnonzero(supported).tolist(),
                costs=scores.tolist() if np.isfinite(scores).all() else None,
                elapsed_ms=1000*(time.perf_counter()-start),
                reason='execution_improvement' if chosen!=winner else 'keep')
    return chosen, info


def pending_retiming(context, cfg, actions, points_m):
    """Decline substitution when a later curve vote could replace H2 by H1.

    Reuse the live timing geometry in the robot frame. Do not assume later
    progress, camera or direction checks will reject a pending request.
    """
    from v70_curve_tracking import curve_request
    from v70_curve_timing import candidates
    job, limit, flipped = context
    pose = job.snapshot_pose
    a = np.asarray(actions) * (1, -1, -1) if flipped else actions
    w = np.asarray(points_m) * (1, -1) if flipped else points_m
    _, request = curve_request(
        job.prior_bend, key=(job.route_index,job.goal_sha256,job.interlock_generation),
        sequence=job.sequence, image=job.image_sha256[-1],
        pose=(pose.x,pose.y,pose.yaw), action=a[0], points=w, directions=(),
        deadband=cfg.drive_steering_deadband_rad, limit=limit,
        tolerance=cfg.turn_tolerance_rad, common_arc=True)
    return request is not None and candidates(a,request) is not None


def sample_travel(poses):
    poses = np.asarray(poses, dtype=float)
    if (poses.ndim != 2 or poses.shape[1] != 3 or len(poses)<2
            or not np.isfinite(poses).all()):
        return None
    d = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
    if not d.sum() > 1.e-6:
        return None
    x = np.r_[0., d.cumsum()]
    keep = np.r_[d>0, True]
    query = np.linspace(0., x[-1], 5)
    knots = np.stack([np.interp(query, x[keep], a[keep]) for a in poses.T], axis=1)
    knots[0], knots[-1] = poses[0], poses[-1]
    return knots
