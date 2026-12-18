"""Fresh K17 amplitude comparison for the unguided manual-stop profile."""
import math
import time
import numpy as np


def bank(points, deadband, limit):
    """Slots after the reference: original, straight, seven signed pairs."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all() or not 0 < deadband < limit:
        return None
    seg = np.diff(p, axis=0, prepend=np.zeros((1, 2)))
    if np.any(seg[:, 0] <= 0):
        return None
    length = np.linalg.norm(seg, axis=1)
    # Sample below, within and above the steering band. Equal translation at
    # every horizon makes comparisons independent of differences in stride.
    levels = np.linspace(deadband, limit, 5)[1:-1]
    profiles = [[deadband / 2] * 4]
    for angle in levels:
        profiles.extend(([angle, angle, 0., 0.], [angle] * 4))
    yaw = np.asarray(profiles)
    heading = np.cumsum(np.vstack([np.zeros(4), yaw, -yaw]), axis=1)
    arcs = np.stack([length * np.cos(heading), length * np.sin(heading)], axis=2)
    return np.concatenate([p[None], arcs.cumsum(1)]).astype(np.float32)


def choose(costs, allowed, energies, incumbent_side, *, robust=False, eligible=None):
    """Require improvement over incumbent, straight and the opposite arc."""
    # Axes: camera, slot, metric (goal NMSE and cosine), prediction step.
    if costs.shape != (2, 17, 2, 4) or allowed.shape != (2, 17):
        return None
    valid = allowed.all(0) & np.isfinite(energies).all(0)
    if (not valid[1] and not robust) or not np.isfinite(costs[:, 1:]).all():
        return None
    scores = np.stack([costs[..., :2].mean(-1), costs[..., -1]], axis=-1)
    options = []
    for idx in range(3, 17):
        side = 1 if idx < 10 else -1
        if not valid[idx] or incumbent_side * side < 0:
            continue
        reflected = idx + 7 * side
        baseline = scores[:, [1, 2, reflected]].min(1)
        if not (scores[:, idx] < baseline).all():
            continue
        if robust:
            # The first symmetric pair is below steering resolution. Treat it
            # only as a probe. Require signed contrast at an adjacent amplitude
            # with the same rollout duration, including agreement at H2 and H4.
            local = idx if side > 0 else idx - 7
            if local == 3:
                continue
            adjacent = [j for j in (local-2, local+2) if 4 <= j <= 9]
            if not any((scores[:, j if side > 0 else j+7] <
                        scores[:, j+7 if side > 0 else j]).all() for j in adjacent):
                continue
        options.append(idx)
        if eligible is not None:
            eligible.append(idx)
    if not options:
        return None
    # Minimize mean four-step cosine distance. Exact opposing ties abstain.
    merit = costs[:, :, 1].mean((0, 2))
    best = min(options, key=lambda i: (merit[i], energies[:, i].mean()))
    if any(merit[j] == merit[best] and (best < 10) != (j < 10) for j in options):
        return None
    return best


def evaluate(planner, state, poses, curves):
    from v70_persistent_planner_fast import (
        SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M as lateral,
        FAST_PATH_VISUAL_LATERAL_FIRST_DY_M as dy_limit,
        FAST_PATH_VISUAL_LATERAL_FIRST_DYAW_RAD as yaw_limit,
        reference_intent_guard)
    dino = state['dino']
    candidates = np.concatenate([state['base_candidates'][:, :1], curves[None]], axis=1)
    ref = state['reference_nomad_x16']
    pool = planner._evaluate_pool(
        candidates=candidates, reference=ref, poses=list(poses),
        history=dino['history_latent_tensor'], goal=dino['goal_latent_tensor'],
        state_static=np.asarray(dino['static_features'], dtype=np.float32))
    safe, _ = reference_intent_guard(
        ref, candidates, pool['safe'], spacing_m=SPACING_M,
        enabled=planner.enable_reference_intent_guard)
    first = pool['actions_h4'][:, :, 0]
    large = (np.abs(first[:, :, 1]) >= dy_limit) | (np.abs(first[:, :, 2]) >= yaw_limit)
    side = np.abs(candidates[:, :, -1, 1] * np.float32(SPACING_M)) >= lateral
    pool['planning_safe'] = (safe & pool['valid'] & pool['safe'] & pool['majority_support']
                             & ~(large & side) & np.isfinite(pool['actions_h4']).all((2, 3)))
    return pool


def first_view_rejects(pool):
    """A necessary condition only. A surviving slot still needs the full paired test."""
    import os
    if os.environ.get("V70_LAZY_TURN_PAIR", "0") != "1":
        return False
    # Work in the same precision as choose(). Every successful turn must
    # strictly beat the incumbent, straight, and opposite arc in EACH view.
    # Do not use a one-view ranking, tie breaker or endpoint direction here.
    c = pool["raw_ltwm_features"][0, :, :8].reshape(17, 2, 4).astype(float)
    if not np.isfinite(c[1:]).all():
        return False
    score = np.stack((c[..., :2].mean(-1), c[..., -1]), -1)
    valid = pool["planning_safe"][0] & np.isfinite(pool["energy"][0])
    for slot in range(3, 17):
        opposite = slot + 7 if slot < 10 else slot - 7
        if valid[slot] and (score[slot] < score[[1, 2, opposite]].min(0)).all():
            return False
    return True


def evaluate_turn_pair(planner, native, other, poses, peer_poses, curves):
    first = evaluate(planner, native, poses, curves)
    if first_view_rejects(first):
        return [first]
    return [first, evaluate(planner, other, peer_poses, curves * np.array([1., -1.], np.float32))]


def compare(planner, native, other, poses, mirror_poses, cfg, execution=None, bend_context=None, early=False, phases=False):
    from v70_persistent_planner_fast import (
        SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M as lateral,
        FAST_PATH_VISUAL_LATERAL_FIRST_DYAW_RAD as yaw_limit)
    info = dict(changed=False, batches=0, reason='ineligible')
    if native.get('abstained', True) or not math.isfinite(float(native.get('archive_energy', math.inf))):
        return None, info
    # A one-sided abstention retains the original consensus result. Do
    # not charge two extra rollouts when one view could not form a plan.
    if other.get('abstained', True) or not math.isfinite(float(other.get('archive_energy', math.inf))):
        return None, dict(info, reason='no_peer_plan')
    for state in (native, other):
        if (state.get('route_intent_direction')
                or state.get('strict_route_intent') or not state.get('live_execution_gate_filter_enabled')
                or state.get('fixed_pool_lateral_execution_authorized')
                or (state.get('directional_recovery') or {}).get('selected')
                or not all(k in state for k in ('reference_nomad_x16', 'base_candidates', 'dino'))):
            return None, info
    original = np.asarray(native['selected_actions_h4'])
    db = cfg.drive_steering_deadband_rad
    if (not cfg.continuous_forward_arc or original.shape != (4, 3)
            or not np.isfinite(original).all() or abs(original[0, 2]) > db):
        return None, dict(info, reason='already_turning_or_invalid')
    curves = bank(native['selected_waypoints'], db, min(yaw_limit, cfg.continuous_forward_arc_max_yaw_rad))
    if curves is None:
        return None, dict(info, reason='geometry')
    start = time.perf_counter()
    extra = None
    if early:
        from v70_early_search import generate
        extra, info['early'] = generate(
            (native,other),native['selected_waypoints'],db,
            min(yaw_limit,cfg.continuous_forward_arc_max_yaw_rad),SPACING_M)
    pools = evaluate_turn_pair(planner, native, other, poses, mirror_poses, curves)
    info.update(batches=len(pools), elapsed_ms=1000*(time.perf_counter()-start))
    masks = np.stack([q['planning_safe'][0] for q in pools])
    energy = np.stack([q['energy'][0] for q in pools])
    cost = np.stack([q['raw_ltwm_features'][0, :, :8] for q in pools]).reshape(len(pools), 17, 2, 4)
    y = float(curves[0, -1, 1] * SPACING_M)
    side = int(np.sign(y)) if abs(y) >= lateral else 0
    info.update(admitted=(np.flatnonzero(masks.all(0)[3:])+3).tolist() if len(pools)==2 else None,
                original_yaw=float(original[0, 2]), endpoint_side=side)
    if not np.allclose(pools[0]['actions_h4'][0, 1], original, atol=1e-5, rtol=0):
        return None, dict(info, reason='archive_mismatch')
    # The old action is a reference, never newly authorized here. The new
    # action still requires admission in BOTH views. Preserve both decisions
    # in the audit so the original rule can be evaluated on the same samples.
    info.update(paired_incumbent=bool(masks[:, 1].all()) if len(pools)==2 else None,
                peer_abstained=False)
    from v70_track import track
    ref_slot = choose(cost.astype(float), masks, energy, side, robust=True) if len(pools)==2 else None
    # First ask the model for the best fully admitted alternative without
    # the endpoint veto. Only reconsider a side with independent visual evidence.
    eligible = []
    free_slot = choose(cost.astype(float), masks, energy, 0, robust=True, eligible=eligible) if len(pools)==2 else None
    evidence = track((native, other))
    prev, prev_reason = reconcile(ref_slot, free_slot, side, evidence.get('legacy', evidence))
    info.update(previous_slot=prev, pre_track_slot=ref_slot, previous_reason=prev_reason,
                previous_actions=None if prev is None else pools[0]['actions_h4'][0,prev].tolist(),
                track=evidence, unrestricted=free_slot)
    idx, how = reconcile(ref_slot, free_slot, side, evidence)
    info.update(track_decision=how, elapsed_ms=1000*(time.perf_counter()-start))
    if extra is not None and idx is None and how == 'keep_initial':
        # Keep the entire original search intact. Only spend another K17
        # batch if the existing paired refinement could not select a turn.
        audit = info['early']
        then = time.perf_counter()
        candidate = evaluate_turn_pair(planner, native, other, poses, mirror_poses, extra)
        if len(candidate) == 1:
            audit.update(batches=1, admitted=None, eligible=[], selection=None,
                         decision='first_view_rejected', elapsed_ms=1000*(time.perf_counter()-then))
            info['elapsed_ms']=1000*(time.perf_counter()-start)
        else:
            m = np.stack([q['planning_safe'][0] for q in candidate])
            e = np.stack([q['energy'][0] for q in candidate])
            c = np.stack([q['raw_ltwm_features'][0,:,:8] for q in candidate]).reshape(2,17,2,4)
            good = []
            restricted = choose(c.astype(float),m,e,side,robust=True)
            free = choose(c.astype(float),m,e,0,robust=True,eligible=good)
            picked, decision = reconcile(restricted,free,side,evidence)
            audit.update(batches=2,admitted=(np.flatnonzero(m.all(0)[3:])+3).tolist(),
                         eligible=good,selection=picked,decision=decision,
                         elapsed_ms=1000*(time.perf_counter()-then))
            info['elapsed_ms']=1000*(time.perf_counter()-start)
            if picked is not None and np.allclose(candidate[0]['actions_h4'][0,1],original,atol=1e-5,rtol=0):
                curves,pools,masks,energy,cost,idx,eligible=extra,candidate,m,e,c,picked,good
                info.update(early_selected=True,original_admitted=info['admitted'],
                            admitted=audit['admitted'],track_decision=decision,
                            paired_incumbent=bool(m[:,1].all()),pre_track_slot=restricted,
                            unrestricted=free)
    if phases and early and execution and how != 'veto':
        from v70_phases import compare_onset, family
        prior = None
        if idx is not None:
            prior = np.stack((cost[:, idx, :, :2].mean(-1), cost[:, idx, :, -1]), -1)
        trial, audit = compare_onset(
            planner, (native, other), (poses, mirror_poses), cfg, execution,
            native['selected_waypoints'], evidence, side, prior, original,
            min(yaw_limit, cfg.continuous_forward_arc_max_yaw_rad), evaluate)
        info.update(phases=audit, elapsed_ms=1000*(time.perf_counter()-start))
        if trial is not None:
            audit.update(previous_index=idx, previous_early=bool(info.get('early_selected')),
                         previous_admitted=info['admitted'])
            curves,pools,masks,energy,cost,idx,eligible = trial
            info.update(early_selected=False, phase_selected=True,
                        admitted=audit['admitted'], paired_incumbent=bool(masks[:,1].all()))
    if idx is None:
        return None, dict(info, reason='no_joint_improvement')
    if execution is not None:
        from v70_execution_probe import rerank
        idx, info['execution'] = rerank(planner, (native, other), cfg, execution,
                                        idx, eligible, pools[0]['actions_h4'][0], cost)
        probe = info['execution']
        nominal = probe['initial']
        if idx != nominal and bend_context is not None:
            from v70_execution_probe import pending_retiming
            probe['proposed'] = idx
            probe['retiming'] = [pending_retiming(
                bend_context, cfg, pools[0]['actions_h4'][0, j],
                curves[j-1] * SPACING_M) for j in (nominal, idx)]
            if any(probe['retiming']):
                idx = nominal
                probe['reason'] = 'defer_to_curve_timing'
        info['elapsed_ms'] = 1000*(time.perf_counter()-start)
    if info.get('phase_selected'):
        info['phases'].update(slot=int(idx), family=family(idx))
    pool = pools[0]
    pts = curves[idx - 1].copy()
    a = pool['actions_h4'][0, idx].copy()
    if not np.allclose(a, pools[1]['actions_h4'][0, idx] * (1, -1, -1), atol=1e-5):
        return None, dict(info, reason='reflection_mismatch')
    e = float(energy[0, idx])
    result = dict(native, archive_source_round=-3, archive_source_candidate=idx,
                  archive_energy=e, archive_candidate_waypoint_units=pts.copy(),
                  selected_waypoints=pts, diagnostic_selected_actions_h4=a.copy(),
                  selected_actions_h4=a, selected_first_action=a[0].copy(),
                  arc_comparison=pool, selection_reason='paired_ltwm_amplitude')
    endpoint = float(pts[-1, 1] * SPACING_M)
    result['reference_intent_guard'] = dict(native['reference_intent_guard'], selected_endpoint_y_m=endpoint)
    if native.get('directional_recovery'):
        result['directional_recovery'] = dict(native['directional_recovery'],
            branch_selected_energy=e, branch_selected_endpoint_y_m=endpoint)
    info.update(changed=True, reason='paired_improvement', slot=int(idx), new_yaw=float(a[0, 2]),
                costs=cost[:, [1, 2, idx]].tolist(), energy=energy[:, [1, idx]].tolist())
    return result, info


def reconcile(selected, alternative, endpoint_side, evidence):
    def direction(idx):
        return 1 if idx < 10 else -1
    if selected is not None:
        if direction(selected) * evidence['now'] < 0:
            return None, 'veto'
        return selected, 'retain'
    if alternative is not None and endpoint_side * direction(alternative) < 0:
        if evidence['stable'] == direction(alternative):
            return alternative, 'confirmed_switch'
        # At startup there may be a single observation replicated across
        # history. Require the full paired LTWM test and a spatial vote in
        # both views. Never treat repetitions as temporal confirmation.
        if evidence.get('prior', -1) is None and evidence['now'] == direction(alternative):
            return alternative, 'single_view_switch'
    return None, 'keep_initial'
