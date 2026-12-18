"""Startup bearing from paired world-model forecasts on fresh observations."""
import math
import time
import cv2
import numpy as np

def axis(image):
    """Use normalized image coordinates. No camera calibration or map required."""
    start=time.perf_counter()
    try:
        gray=cv2.resize(np.asarray(image.convert("L")), (320,240))
        lines=cv2.createLineSegmentDetector().detect(gray)[0]
        if lines is None:
            return None
        a,b=lines[:,0,:2],lines[:,0,2:]
        length=np.linalg.norm(a-b,axis=1)
        use=(length>=16)&(abs(a[:,0]-b[:,0])>.2*length)&(abs(a[:,1]-b[:,1])>.1*length)
        if use.sum()<6:
            return None
        weight=length[use]
        p=(a[use]+b[use])*.5
        u=(b[use]-a[use])/weight[:,None]
        grid=np.stack(np.meshgrid(np.arange(80,241,4),np.arange(76,165,4)),-1).reshape(-1,2).astype('f')
        q=p[None]-grid[:,None]
        distance=np.linalg.norm(q,axis=2)
        sine=np.abs(q[:,:,0]*u[:,1]-q[:,:,1]*u[:,0])/np.maximum(distance,1.)
        votes=np.maximum(0.,1.-(sine/.06)**2)*(distance>weight*.5)*weight
        score=votes.sum(1)
        best=int(score.argmax())
        ok=votes[best]>0
        v=q[best,ok]
        if len(v)<6 or not all(np.count_nonzero(x)>1 for x in
                (v[:,0]<0,v[:,0]>0,v[:,1]<0,v[:,1]>0)):
            return None
        return dict(offset=float(grid[best,0]/320.-.5),confidence=float(score[best]/weight.sum()),
                    lines=int(ok.sum()),ms=(time.perf_counter()-start)*1000.)
    except (AttributeError,TypeError,ValueError,cv2.error):
        return None


def session(job, previous):
    """One startup episode. A missed, stale or contrary vote ends it."""
    if not job.motion_authorized_at_snapshot or job.visual_recheck_only:
        return None
    key = (job.goal_sha256, job.route_index, job.interlock_generation)
    if not job.sequence:
        return key, 0
    if (not previous or job.sequence >= 4 or previous[0] != key
            or previous[1]+1 != job.sequence or previous[2] == job.image_sha256[-1]
            or not previous[3] < job.snapshot_time):
        return None
    return key, previous[4]


def bank(states, cfg):
    ref = np.concatenate([s['reference_nomad_x16'][0] for s in states])
    if ref.ndim != 3 or ref.shape[1:] != (4,2) or not np.isfinite(ref).all():
        return None
    step = np.median(np.linalg.norm(np.diff(ref, axis=1,
        prepend=np.zeros((len(ref),1,2))), axis=2), axis=0)
    a = cfg.drive_steering_deadband_rad
    b = cfg.continuous_forward_arc_max_yaw_rad
    if not 0 < a < b or np.any(step <= 0):
        return None
    v = (a+b)/2
    y = np.array([[a]*4,[v]*4,[b]*4,[v,v,0,0],[0,0,v,v],[0,v,v,0],[v,0,v,0]])
    h = np.vstack([np.zeros(4),y,-y,np.zeros(4)]).cumsum(1)
    return (np.stack([np.cos(h),np.sin(h)],-1)*step[None,:,None]).cumsum(1).astype('f')


def vote(pools):
    """Estimate a bearing only. No probe is issued as an action."""
    valid = np.logical_and.reduce([p['valid'][0] & p['majority_support'][0] for p in pools])
    ids = np.flatnonzero(valid[2:9] & valid[9:16])+2
    if len(ids)<2:
        return {}
    cost = np.stack([p['raw_ltwm_features'][0,:,:8] for p in pools]).reshape(2,17,2,4)
    c = cost.astype(float)[:,:,:,:2].mean(-1)
    delta = (c[:,ids+7] - c[:,ids]).mean(1)
    if not np.isfinite(delta).all():
        return {}
    sign = int(np.sign(delta[0,0]))
    if not np.all(sign*delta > 1.e-7):
        return {}
    preferred = ids if sign > 0 else ids+7
    # Average ranks rather than summing two differently scaled metrics.
    scores = c[:,preferred]
    ranks = (scores[:,None,:,:] < scores[:,:,None,:]).sum(2).mean((0,2))
    best = preferred[ranks == ranks.min()]
    yaw = pools[0]['actions_h4'][0,best,:2,2]
    turn = float(yaw.mean())
    if sign*turn <= 0 or not math.isfinite(turn):
        return {}
    return dict(turn=turn, pairs=len(ids), delta=delta.tolist())



def direction(pool, sign):
    """Ask whether the lower-loss half turns more to one side than the rest."""
    ok = np.array(pool['majority_support'][0], dtype=bool, copy=True)
    ok[0] = False
    if ok.sum() < 4:
        return 0
    a = np.asarray(pool['actions_h4'][0,ok,:2],float)
    y = np.asarray(pool['raw_ltwm_features'][0,ok,:8],float).reshape(-1,2,4)[:,:,:2].mean(-1)
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        return 0
    yaw = a[:,:,2].sum(1)*sign
    weight = np.sign(y-np.median(y,axis=0))
    diff = (yaw-yaw.mean())@weight
    return (1 if (diff < -1.e-7).all() else -1 if (diff > 1.e-7).all() else 0)


def revise(states, previous):
    # All candidate yaw signs are mapped into the physical camera frame.
    # Only a fresh two-view confirmation can continue the initial heading.
    if not all('fixed' in s for s in states) or not math.isfinite(previous):
        return {}
    votes = [direction(s['fixed'],sign) for s,sign in zip(states,(1,-1))]
    cue = dict(fixed_votes=votes)
    if all(side*previous>0 for side in votes):
        cue['turn'] = previous
    return cue


def observe(planner, states, poses, image, cfg, previous=None):
    from v70_amplitude import evaluate
    if not cfg.continuous_forward_arc or any(
        s.get('abstained',True) or not math.isfinite(float(s.get('archive_energy',math.inf)))
        or not s.get('live_execution_gate_filter_enabled')
        or s.get('fixed_pool_lateral_execution_authorized')
        or (s.get('directional_recovery') or {}).get('selected')
        or not all(k in s for k in ('reference_nomad_x16','dino','base_candidates'))
        for s in states):
        return {}
    if previous is not None:
        return revise(states,previous)
    vp = axis(image)
    if vp and abs(vp['offset'])<=.05 and vp['confidence']>=.5:
        return dict(centered=True)
    # Reject the correction before spending latency on a probe if the
    # two existing pools disagree in robot coordinates.
    if not all("fixed" in s for s in states):
        return {}
    votes = [direction(s["fixed"],sign) for s,sign in zip(states,(1,-1))]
    if not votes[0] or votes[0] != votes[1]:
        return dict(fixed_votes=votes)
    curves = bank(states,cfg)
    if curves is None:
        return {}
    t = time.perf_counter()
    pools = [evaluate(planner,s,q,curves*np.array([1,sign],dtype='f'))
             for s,q,sign in zip(states,poses,(1,-1))]
    prediction = vote(pools)
    if prediction.get("turn",0.) * votes[0] <= 0:
        prediction = {}
    return dict(prediction, fixed_votes=votes, batches=2, ms=1000*(time.perf_counter()-t))


def steer(job, previous, cue, pose, prefix, cfg, limit, rebase_limit=None):
    context = session(job,previous)
    turn = float(cue.get('turn',0.))
    drift = math.remainder(pose.yaw-job.snapshot_pose.yaw, math.tau)
    if not context or not all(math.isfinite(x) for x in (turn,drift,job.snapshot_time,limit)):
        return None,None
    db = cfg.drive_steering_deadband_rad
    # The live node already validated the snapshot age and translation,
    # then rebased the accepted forward stride before calling this function.
    if abs(drift)>(db if rebase_limit is None else rebase_limit) or context[1]*turn<0:
        return None,None
    bound = min(limit,cfg.continuous_forward_arc_max_yaw_rad)
    # The vote covers H1+H2. Deduct rotation already completed during
    # planning. Never command more than a single predicted turn.
    residual = 2*turn-drift
    bound = min(bound,abs(turn))
    yaw = float(np.clip(residual,-bound,bound))
    if yaw*turn<=0 or abs(yaw)<=db:
        return None,None
    a = np.asarray(prefix,dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all() or a[0,0]<=0:
        return None,None
    state = (context[0],job.sequence,job.image_sha256[-1],job.snapshot_time,turn)
    if a[0,2]*yaw >= yaw*yaw:
        return state,None
    # Same stride, bounded bearing update, no stale continuation.
    distance = math.hypot(*a[0,:2])
    return state,np.array([[distance*math.cos(yaw),distance*math.sin(yaw),yaw]],np.float32)
