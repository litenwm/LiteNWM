"""First-request refinement using a calibrated, bridge-limited H1/H2 rollout."""
import math
import time
import numpy as np

from v70_execution_probe import project, canonical


def signature(motion, cfg):
    # One angular tolerance and one completion tolerance are the resolutions
    # of the actual follower. Compare the path, not only the final heading.
    scale = np.array([cfg.drive_completion_tolerance_m,
                      cfg.drive_completion_tolerance_m, cfg.turn_tolerance_rad])
    if (scale <= 0).any() or not np.isfinite(motion).all():
        return None
    yaw = np.cumsum(motion[:, 2])
    prev = np.r_[0., yaw[:-1]]
    z = (motion[:, 0]+1j*motion[:, 1])*np.exp(1j*prev)
    xy = np.cumsum(z)
    return np.rint(np.stack([xy.real, xy.imag, yaw], axis=1)/scale).astype(int)


def generate(points, cfg, settings, limit):
    from planning.nomad_action_adapter import nomad_waypoints_to_local_actions
    lag, gain, *gates = settings
    p = np.asarray(points, dtype=float)
    dead = cfg.drive_steering_deadband_rad
    if p.shape != (4, 2) or not np.isfinite(p).all() or not 0 < dead < limit:
        return None
    delta = np.diff(p, axis=0, prepend=np.zeros((1, 2)))
    if (delta[:, 0] <= 0).any():
        return None
    strides = np.linalg.norm(delta, axis=1)
    # Preserve all stride lengths. Sample only the follower's steering band.
    turns = np.linspace(dead, limit, 10)[1:-1]
    shapes = np.array([[1,1,0,0], [1,0,0,0], [1,.5,.5,0]], dtype=float)
    yaw = (turns[:,None,None]*shapes).reshape(-1,4)
    heading = np.vstack([np.zeros(4), yaw]).cumsum(1)
    arcs = (np.stack([np.cos(heading),np.sin(heading)],axis=2)
            *strides[None,:,None]).cumsum(1)
    source = np.concatenate([p[None],arcs]).astype(np.float32)
    acts = nomad_waypoints_to_local_actions(source,dataset='recon')
    paths = {}
    classes = {}
    for i,a in enumerate(acts):
        q = project(a,cfg,lag,gain,gates,distance_knots=True)
        if q is None:
            continue
        motion, count = q
        sig = signature(motion,cfg)
        if sig is None:
            continue
        paths[i] = motion
        if i >= 2 and sig[-1,2] > 0:
            classes.setdefault(tuple(sig.ravel()), []).append(i)
    if 0 not in paths or 1 not in paths or len(classes) < 2:
        return None
    # Retain one central representative per motion class. Fill the K17 pool
    # by farthest-point sampling on the physical poses, starting at straight.
    options = {ids[(len(ids)-1)//2]:np.array(key) for key,ids in classes.items()}
    picked = []
    basis = [signature(paths[1],cfg).ravel()]
    while options and len(picked)<7:
        k = max(options, key=lambda j:min(np.linalg.norm(options[j]-v) for v in basis))
        picked.append(k)
        basis.append(options.pop(k))
    curves = np.zeros((16,4,2),np.float32)
    physical = np.zeros((17,4,3),np.float32)
    curves[:2] = source[:2]
    physical[1:3] = [paths[0],paths[1]]
    live = [1,2]
    # Mask padding explicitly. Duplicates go after all real slots in each half.
    for j in range(7):
        slot = j+3
        if j >= len(picked):
            curves[slot-1] = curves[slot+6] = source[1]
            continue
        k = picked[j]
        curves[slot-1] = source[k]
        curves[slot+6] = source[k]*[1,-1]
        physical[slot] = paths[k]
        physical[slot+7] = paths[k]*[1,-1,-1]
        live += [slot,slot+7]
    return curves, physical, live, dict(draws=len(yaw), classes=len(classes),
             representatives=picked, profiles=[yaw[i-2].tolist() for i in picked])


def contrast(cost,j,opposite):
    # Both views and both LTWM metrics must favor this direction.
    return bool(np.all(cost[:,j].mean(-1) < cost[:,opposite].mean(-1)))


def choose(scores, support, physical, live, cfg, side, vote):
    if not (support[1] and support[2]) or not np.isfinite(scores[:,live]).all():
        return []
    ids = []
    current = signature(physical[1],cfg)
    for j in live[2:]:
        sign = 1 if j<10 else -1
        opposite = j+7*sign
        if (not support[j] or not support[opposite] or vote*sign < 0
                or (side*sign < 0 and vote!=sign)):
            continue
        if np.array_equal(signature(physical[j],cfg),current):
            continue
        if not all(contrast(scores,j,k) for k in (1,2,opposite)):
            continue
        if not any(k!=j and (k<10)==(j<10) and support[k] and support[k+7*sign]
                   and contrast(scores,k,k+7*sign) for k in live[2:]):
            continue
        ids.append(j)
    return ids


def refine_start(planner, states, poses, initial, prior, cfg, settings, *, lazy_start=False):
    from v70_persistent_planner_fast import (cem, SPACING_M,
        FAST_PATH_VISUAL_LATERAL_FIRST_DYAW_RAD as cap,
        FAST_PATH_VISUAL_LATERAL_ENDPOINT_M as lateral)
    from v70_amplitude import evaluate
    from v70_track import track
    now = time.perf_counter()
    audit = dict(pairs=0, changed=False)
    def done(reason, result=None):
        audit.update(reason=reason, elapsed_ms=1000*(time.perf_counter()-now))
        return result,audit
    if not cfg.continuous_forward_arc or prior.get('track_decision')=='veto':
        return done('context')
    for s in states:
        if (s.get('abstained',True) or not math.isfinite(float(s.get('archive_energy',math.inf)))
                or s.get('route_intent_direction') or s.get('strict_route_intent')
                or not s.get('live_execution_gate_filter_enabled')
                or s.get('fixed_pool_lateral_execution_authorized')
                or (s.get('directional_recovery') or {}).get('selected')
                or not all(k in s for k in ('dino','reference_nomad_x16','base_candidates'))):
            return done('missing_pair_or_directed')
    a = np.asarray(initial['selected_actions_h4'])
    if a.shape!=(4,3) or not np.isfinite(a).all():
        return done('geometry')
    bank = generate(initial['selected_waypoints'],cfg,settings,
                    min(cap,cfg.continuous_forward_arc_max_yaw_rad))
    if bank is None:
        return done('indistinguishable')
    w,x,live,meta = bank
    audit.update(meta, live=live, predictions=x.tolist(), incumbent=a.tolist())
    evidence = prior.get('track') or track(states)
    vote = int(evidence.get('now',0))
    endpoint = float(w[0,-1,1]*SPACING_M)
    side = int(np.sign(endpoint)) if abs(endpoint)>=lateral else 0
    if abs(a[0,2])>cfg.drive_steering_deadband_rad:
        side = int(np.sign(a[0,2]))
    audit.update(vote=vote,side=side)
    # Stage 1 ranks the executable motion, including when the original
    # proposal is already turning. No external direction or map is used.
    ids = canonical(x,np.isin(np.arange(17),live))
    predicted = []
    supported = np.ones(17,bool)
    for s,sign in zip(states,(1,-1)):
        d = s['dino']
        features = cem.compute_ltwm_features(
            (x*np.array([1,sign,sign],np.float32))[None],d['history_latent_tensor'],
            d['goal_latent_tensor'],planner.ltwm_members,planner.device)
        predicted.append(features['raw_ltwm_features'][0,:,:8].reshape(17,2,4))
        supported &= features['majority_support'][0]
        # Every joint option needs both its own contrast and a supporting
        # neighbour in each view. Intersecting support can only remove options.
        # The caller keeps both views when prefer_peer may need the raw scores.
        if lazy_start and sign == 1:
            first = predicted[0].astype(float)[None, ids]
            mask = supported[ids] & np.isin(np.arange(17), live)
            if np.isfinite(first[:, live]).all() and not choose(
                    first, mask, x, live, cfg, side, vote):
                audit.update(pairs=1, physical_batches=1, physical_options=[],
                             supported=None, physical_costs=None)
                return done('no_physical_advantage')
    scores = np.stack(predicted).astype(float)[:,ids]
    support = supported[ids] & np.isin(np.arange(17),live)
    options = choose(scores,support,x,live,cfg,side,vote)
    audit.update(pairs=1, physical_batches=2, supported=np.flatnonzero(support).tolist(),
                 physical_options=options, physical_costs=scores.tolist() if np.isfinite(scores).all() else None)
    if not options:
        return done('no_physical_advantage')
    # Stage 2 retains the original planner, safety, support, and learned gates.
    pools = [evaluate(planner,states[0],poses[0],w),
             evaluate(planner,states[1],poses[1],w*np.array([1.,-1.],np.float32))]
    mask = np.stack([q['planning_safe'][0] for q in pools]).all(0)
    energy = np.stack([q['energy'][0] for q in pools])
    cost = np.stack([q['raw_ltwm_features'][0,:,:8] for q in pools]).reshape(2,17,2,4)
    audit.update(pairs=2, admitted=[j for j in live[2:] if mask[j]])
    if not np.allclose(a,pools[0]['actions_h4'][0,1],atol=1e-5,rtol=0):
        return done('reference_mismatch')
    if not np.isfinite(cost[:,live]).all():
        return done('nonfinite')
    near_end = np.stack([cost[...,:2].mean(-1),cost[...,-1]],-1)
    choices = []
    for j in options:
        sign = 1 if j<10 else -1
        if not mask[j] or not np.isfinite(energy[:,j]).all():
            continue
        if not (near_end[:,j]<near_end[:,[1,2,j+7*sign]].min(1)).all():
            continue
        if not any(k!=j and (k<10)==(j<10) and
                   (near_end[:,k]<near_end[:,k+7*sign]).all() for k in live[2:]):
            continue
        choices.append(j)
    audit.update(eligible=choices)
    if not choices:
        return done('no_nominal_advantage')
    if len({j<10 for j in choices})>1:
        return done('direction_conflict')
    j = min(choices,key=lambda k:(scores[:,k,1].mean(),energy[:,k].mean()))
    action = pools[0]['actions_h4'][0,j].copy()
    if not np.allclose(action,pools[1]['actions_h4'][0,j]*[1,-1,-1],atol=1e-5):
        return done('reflection')
    points = w[j-1].copy()
    y = float(points[-1,1]*SPACING_M)
    e = float(energy[0,j])
    result = dict(initial,archive_source_round=-3,archive_source_candidate=j,
                  archive_energy=e,archive_candidate_waypoint_units=points.copy(),
                  selected_waypoints=points,diagnostic_selected_actions_h4=action.copy(),
                  selected_actions_h4=action,selected_first_action=action[0].copy(),
                  arc_comparison=pools[0],selection_reason='startup_motion')
    result['reference_intent_guard']=dict(initial['reference_intent_guard'],selected_endpoint_y_m=y)
    if initial.get('directional_recovery'):
        result['directional_recovery']=dict(initial['directional_recovery'],
            branch_selected_energy=e,branch_selected_endpoint_y_m=y)
    audit.update(changed=True,slot=j,nominal_costs=cost[:,[1,2,j,j+(7 if j<10 else -7)]].tolist())
    return done('startup_motion',result)
