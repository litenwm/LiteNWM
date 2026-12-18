"""Compare the onset of matched-distance turns using already observed DINO evidence."""
import time
import numpy as np


def direction(track, endpoint):
    """Two distinct frames. A weak vote can corroborate, never reverse, an endpoint."""
    prev = track.get('prior')
    if prev not in (0, 1, 2):
        return 0
    stable = track.get('stable', 0)
    if stable in (-1, 1) and stable == track.get('now'):
        return int(stable)
    votes = track.get('votes', ())
    match = track.get('matches', ())
    if not endpoint or len(votes) != 4 or len(match) != 2:
        return 0
    if endpoint not in (votes[prev], votes[-1]):
        return 0
    for i in (prev, -1):
        for view, sign in zip(match, (endpoint, -endpoint)):
            if len(view) != 4 or not sign * view[i][2] > 0:
                return 0
    return int(endpoint)


def bank(original, deadband, limit):
    points = np.asarray(original, dtype=float)
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or not 0 < deadband < limit):
        return None
    delta = np.diff(points, axis=0, prepend=np.zeros((1, 2)))
    if np.any(delta[:, 0] <= 0):
        return None
    stride = np.linalg.norm(delta, axis=1)
    # Two amplitudes for each schedule, one sub-deadband control pair.
    patterns = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]], dtype=float)
    levels = np.linspace(deadband, limit, 4)[1:3]
    turns = np.vstack([np.full((1, 4), deadband/2),
                       levels[0]*patterns, levels[1]*patterns])
    headings = np.vstack([np.zeros(4), turns, -turns]).cumsum(1)
    curves = np.stack([np.cos(headings), np.sin(headings)], axis=2)
    return np.concatenate([points[None], (curves*stride[None,:,None]).cumsum(1)]).astype(np.float32)


def family(j):
    return ('immediate', 'deferred', 'split')[((j-3) % 7 - 1) % 3]


def shortlist(cost, masks, energy, sign, incumbent=None):
    """Both views, both metrics, near prefix and terminal prediction."""
    if (cost.shape != (2, 17, 2, 4) or sign not in (-1, 1)
            or not np.isfinite(cost[:, 1:]).all()):
        return []
    scores = np.stack((cost[..., :2].mean(-1), cost[..., -1]), -1)
    eligible = []
    for j in range(4 if sign > 0 else 11, 10 if sign > 0 else 17):
        if not masks[:, j].all() or not np.isfinite(energy[:, j]).all():
            continue
        peer = j + 3 if (j-3)%7 <= 3 else j - 3
        if not (scores[:, peer] < scores[:, peer+7*sign]).all():
            continue
        if not (scores[:, j] < scores[:, [1, 2, j+7*sign]].min(1)).all():
            continue
        if incumbent is not None and not (scores[:, j] < incumbent).all():
            continue
        eligible.append(j)
    return sorted(eligible, key=lambda j: (cost[:, j, 1].mean(), energy[:, j].mean()))


def compare_onset(planner, states, poses, cfg, settings, base, evidence,
                  endpoint, previous, original, limit, evaluate):
    sign = direction(evidence, endpoint)
    report = dict(direction=sign, batches=0, reason='no_confirmation')
    if not sign:
        return None, report
    w = bank(base, cfg.drive_steering_deadband_rad, limit)
    if w is None:
        return None, dict(report, reason='geometry')
    start = time.perf_counter()
    from v70_amplitude import first_view_rejects
    first = evaluate(planner, states[0], poses[0], w)
    if first_view_rejects(first):
        return None, dict(report, batches=1, reason='first_view_rejected', eligible=[],
                          elapsed_ms=1000*(time.perf_counter()-start))
    pair = [first, evaluate(planner, states[1], poses[1], w * np.array([1., -1.], np.float32))]
    mask = np.stack([q['planning_safe'][0] for q in pair])
    e = np.stack([q['energy'][0] for q in pair])
    c = np.stack([q['raw_ltwm_features'][0, :, :8] for q in pair]).reshape(2,17,2,4)
    report.update(batches=2, admitted=(np.flatnonzero(mask.all(0)[3:])+3).tolist(),
                  cosine=c[:,:,1].mean(-1).tolist() if np.isfinite(c).all() else None)
    result = None
    eligible = shortlist(c.astype(float), mask, e, sign, previous)
    report.update(eligible=eligible, reason='no_advantage')
    if not np.allclose(pair[0]['actions_h4'][0,1], original, atol=1.e-5, rtol=0):
        report['reason'] = 'geometry_mismatch'
    elif eligible:
        from v70_execution_probe import project
        lag, gain, *gates = settings
        # A deferred plan is meaningful only with an executable second stride.
        usable = []
        for j in eligible:
            motion = project(pair[0]['actions_h4'][0,j], cfg, lag, gain, gates)
            if motion is not None and (family(j) != 'deferred' or motion[1] >= 2):
                usable.append(j)
        report.update(usable=usable, reason='prefix_unavailable')
        if usable:
            result = w, pair, mask, e, c, usable[0], usable
            report.update(reason='selected', nominal=usable[0])
    report['elapsed_ms'] = 1000*(time.perf_counter()-start)
    return result, report
