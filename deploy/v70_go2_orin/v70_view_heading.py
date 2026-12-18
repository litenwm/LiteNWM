"""Directional evidence from the deployed DINO backbone, in camera coordinates."""
from __future__ import annotations
import math
import os
import time
import numpy as np
from v70_ltwm_align import axis, bank, vote


def classify(scores):
    # Two descriptors, original + mirror, two scales, three horizontal views.
    if scores.shape != (2,2,2,3) or not np.isfinite(scores).all():
        return 0
    return _unanimous_side(scores)


def _unanimous_side(scores):
    means=scores.mean(1)
    for winner in (0,2):
        if (means[:,:,winner,None]>np.delete(means,winner,axis=2)).all():
            return 1-winner
    return 0


def locate(planner,image,goal,lazy_start=False):
    import torch
    from v70_persistent_planner_fast import preprocess_pil,extract_dinov3_patch_tokens
    t0=time.perf_counter()
    w,h=image.size
    patches=[goal]
    for scale in (.5,.75):
        width,height=int(w*scale),int(h*scale)
        y=(h-height)//2
        for x in (0,(w-width)//2,w-width):
            patches.append(image.crop((x,y,x+width,y+height)))
    with torch.inference_mode():
        pixels=torch.stack([preprocess_pil(x) for x in patches]).to(planner.device)
        batch=torch.cat([pixels,pixels.flip(-1)])
        def encode(x):
            return planner.dino_backbone(pixel_values=x).last_hidden_state

        def similarities(hidden):
            def score(z):
                z = torch.nn.functional.normalize(z, dim=-1).view(2, len(patches), -1)
                return (z[:, :1] * z[:, 1:]).sum(-1).view(2, 2, 3)
            return torch.stack([score(hidden[:, 0]),
                                score(extract_dinov3_patch_tokens(hidden).mean(1))]).cpu().numpy()

        if lazy_start:
            # Keep the original batch sizes (4, 4, 4, 2). Evaluate the first
            # scale in both orientations before requesting the remaining six
            # crops. A tie, centre win or descriptor disagreement here rules
            # out both signed decisions. Never authorize a one-scale turn.
            direct = encode(batch[:4])
            mirror = encode(batch[7:11])
            # Retain the full scoring layout so reductions have the same shape.
            # Only the first scale is inspected. Padding cannot cast a vote.
            first = similarities(torch.cat((direct, direct[1:], mirror, mirror[1:])).float())
            partial = first[:, :, :1]
            if np.isfinite(partial).all() and not _unanimous_side(partial):
                return dict(side=0, dino_views=8, dino_ms=1000*(time.perf_counter()-t0))
            rest = encode(torch.cat((batch[4:7], batch[11:12])))
            hidden = torch.cat((direct, rest[:3], mirror, rest[3:], encode(batch[12:])))
        else:
            hidden = torch.cat([encode(x) for x in batch.split(4)])
        scores = similarities(hidden.float())
    return dict(side=classify(scores), dino_ms=1000*(time.perf_counter()-t0))


def _optional_location(planner, image, goal, job):
    """Skip only the extra crop batch. Never change a learned gate or reuse a cue."""
    cutoff = getattr(job, "optional_probe_cutoff", None)
    if cutoff is not None and (job.motion_prefetch or job.settle_prefetch):
        remaining = cutoff - time.monotonic()
        if not math.isfinite(remaining) or remaining <= 0:
            return {"budget_skip": "dino_crops"}
    if (os.environ.get("V70_LAZY_START") == "1" and getattr(job, "sequence", None) == 0
            and not job.motion_prefetch and not job.settle_prefetch):
        return locate(planner, image, goal, True)
    return locate(planner,image,goal)


def observe(planner, states, poses, image, goal, cfg, job, prior):
    from v70_amplitude import evaluate
    # A visual corridor can persist across a missing peer proposal. Limit
    # this case to damping one admitted stride along the current axis.
    # Never infer a new turn from the remaining pool alone.
    accepted=[s for s in states if not s.get('abstained',True)]
    if (cfg.continuous_forward_arc and prior and prior[4]=='axis' and len(accepted)==1
            and len(states)==2 and accepted[0].get('live_execution_gate_filter_enabled')
            and not (accepted[0].get('directional_recovery') or {}).get('selected')
            and not accepted[0].get('fixed_pool_lateral_execution_authorized')
            and math.isfinite(float(accepted[0].get('archive_energy',math.inf)))
            and prior[0]==(job.goal_sha256,job.route_index,job.interlock_generation)
            and prior[1]<job.sequence<=prior[1]+4 and prior[2]<job.snapshot_time
            and prior[3]!=job.image_sha256[-1]
            and abs(math.remainder(job.snapshot_pose.yaw-prior[7],math.tau))<=cfg.turn_tolerance_rad):
        vp=axis(image)
        if vp and abs(vp['offset'])<=.05 and vp['confidence']>=.25:
            return dict(mode='axis',sign=0,count=0,anchor=prior[7],single=True)
        if prior[5]:
            cue=_optional_location(planner,image,goal,job)
            if cue.get("budget_skip"):return cue
            if cue['side']==prior[5]:
                return dict(cue,mode='axis',sign=prior[5],count=prior[6],anchor=prior[7],single=True)
            return cue
        return {}
    if not cfg.continuous_forward_arc or any(
            s.get('abstained',True) or not math.isfinite(float(s.get('archive_energy',math.inf)))
            or not s.get('live_execution_gate_filter_enabled') or s.get('fixed_pool_lateral_execution_authorized')
            or (s.get('directional_recovery') or {}).get('selected')
            or not all(k in s for k in ('reference_nomad_x16','dino','base_candidates'))
            for s in states):
        return {}
    key=(job.goal_sha256,job.route_index,job.interlock_generation)
    if job.sequence:
        if (not prior or prior[0]!=key or not prior[1]<job.sequence<=prior[1]+4
                or not prior[2]<job.snapshot_time or prior[3]==job.image_sha256[-1]):
            return {}
        mode,sign,count,anchor=prior[4:]
    else:
        mode,sign,count,anchor='new',0,0,job.snapshot_pose.yaw
    cap=cfg.continuous_forward_arc_max_yaw_rad
    if mode in ('new','axis'):
        vp=axis(image)
        if vp and abs(vp['offset'])<=.05 and vp['confidence']>=(.25 if mode=='axis' else .5):
            if abs(math.remainder(anchor-job.snapshot_pose.yaw,math.tau))>cfg.turn_tolerance_rad:
                return {}
            return dict(mode='axis',sign=0,count=0,anchor=anchor,confidence=vp['confidence'])
    cue=_optional_location(planner,image,goal,job)
    if cue.get("budget_skip"):return cue
    side=cue['side']
    if mode=='axis':
        # Reconfirm an exit using distinct visual frames after perspective support ends.
        if not side or side!=sign:
            if count>=3:return cue
            return dict(cue,mode='axis',sign=side,count=count+1,anchor=anchor)
        return dict(cue,mode='bend',sign=side,count=1,anchor=anchor,turn=side*cap)
    if not side or side*sign<0:
        return cue
    if mode in ('bend','turn'):
        if count>=4:
            return cue
        return dict(cue,mode=mode,sign=side,count=count+1,anchor=anchor,turn=side*cap)
    curves=bank(states,cfg)
    if curves is None:
        return cue
    t=time.perf_counter()
    pools=[evaluate(planner,s,q,curves*np.array([1,r],dtype='f'))
           for s,q,r in zip(states,poses,(1,-1))]
    cue.update(batches=2,ms=1000*(time.perf_counter()-t))
    pred=vote(pools)
    if pred.get('turn',0)*side<=0:
        return cue
    return dict(cue,**pred,mode='turn',sign=side,count=1,anchor=anchor)


def steer(job,prior,cue,pose,prefix,cfg,limit,rebase_limit=None):
    if not job.motion_authorized_at_snapshot or job.visual_recheck_only or not cue.get('mode'):
        return None,None
    key=(job.goal_sha256,job.route_index,job.interlock_generation)
    a=np.asarray(prefix,dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all() or a[0,0]<=0:
        return None,None
    drift=math.remainder(pose.yaw-job.snapshot_pose.yaw,math.tau)
    if not math.isfinite(drift) or abs(drift)>(rebase_limit or cfg.drive_steering_deadband_rad):
        return None,None
    state=(key,job.sequence,job.snapshot_time,job.image_sha256[-1],cue['mode'],cue['sign'],cue['count'],cue['anchor'])
    if cue['mode']=='axis':
        if abs(math.remainder(pose.yaw-cue['anchor'],math.tau))>cfg.turn_tolerance_rad:
            return None,None
        return state,np.array([[a[0,0],0.,0.]],np.float32)
    turn=cue['turn']
    bound=min(limit,abs(turn),cfg.continuous_forward_arc_max_yaw_rad)
    yaw=float(np.clip(2*turn-drift,-bound,bound))
    if not math.isfinite(yaw) or yaw*turn<=0 or abs(yaw)<=cfg.drive_steering_deadband_rad:
        return None,None
    if a[0,2]*yaw>=yaw*yaw:
        return state,None
    d=math.hypot(*a[0,:2])
    return state,np.array([[d*math.cos(yaw),d*math.sin(yaw),yaw]],np.float32)
