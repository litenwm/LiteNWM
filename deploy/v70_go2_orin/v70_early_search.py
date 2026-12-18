"""Build an additional fixed-size proposal bank from the LTWM-scored NoMaD draw."""
import numpy as np


def elite(state):
    """Rank within each view. Only the shape of a proposal is transferred."""
    pool = state.get('fixed') or {}
    if not all(k in pool for k in ('actions_h4','raw_ltwm_features')):
        return None
    a = np.asarray(pool['actions_h4'][0,1:], dtype=float)
    c = np.asarray(pool['raw_ltwm_features'][0,1:,:8], dtype=float)
    if a.shape != (16,4,3) or c.shape != (16,8):
        return None
    ok = np.isfinite(c).all(1) & np.isfinite(a).all((1,2)) & (a[:,:,0]>0).all(1)
    if ok.sum() < 4:
        return None
    # A top quartile on each metric, with equal weight to near and far steps.
    # Unsupported NoMaD samples may suggest shape, never authorize motion.
    a,c = a[ok],c[ok].reshape(-1,2,4)
    values = np.stack([c[:,:,:2].mean(2),c[:,:,2:].mean(2)],-1)
    ranks = (values[:,None] > values[None,:]).sum(1).mean((1,2))
    best = ranks <= np.partition(ranks, max(0,len(a)//4-1))[max(0,len(a)//4-1)]
    if best.all():
        return None
    z = a[best]
    # Heading magnitudes remove the sign convention of the selected view.
    yaw = np.median(abs(z[:,:,2]),axis=0)
    stride = np.median(np.linalg.norm(z[:,:,:2],axis=2),axis=0)
    return yaw, stride, int(len(z))


def generate(states, original, deadband, limit, spacing):
    estimates = [elite(s) for s in states]
    if any(e is None for e in estimates):
        return None, dict(reason='no_elite')
    p=np.asarray(original,dtype=float)
    if p.shape!=(4,2) or not np.isfinite(p).all() or not 0<deadband<limit or spacing<=0:
        return None, dict(reason='geometry')
    lengths=np.linalg.norm(np.diff(p,axis=0,prepend=np.zeros((1,2))),axis=1)
    if not (lengths>0).all():
        return None, dict(reason='geometry')
    raw=np.mean([e[0] for e in estimates],axis=0)
    # Transfer relative stride timing, preserving total and first-step distance.
    stride=np.mean([e[1] for e in estimates],axis=0)
    tail=stride[1:]*lengths[1:].sum()/stride[1:].sum()
    lengths[1:] = (lengths[1:]+tail)*.5
    # One family releases steering after H1. The other continues with the
    # elite curvature profile. Keep the original seven signed pairs separately.
    lo,mid,hi=np.linspace(deadband,limit,5)[1:-1]
    center=np.clip(raw[0],lo,hi)
    levels=np.array([(deadband+center)/2,center,(center+limit)/2])
    follow=np.minimum(1.,raw[1:]/max(deadband,raw[0]))
    if not np.any(follow>0):
        return None, dict(reason='flat_tail')
    turns = np.zeros((7,4))
    turns[0]=np.minimum(raw,deadband/2)
    for j,u in enumerate(levels):
        turns[1+2*j,0]=turns[2+2*j,0]=u
        turns[2+2*j,1:]=np.minimum(u*follow,hi)
    yaw = np.vstack((np.zeros((1,4)), turns, -turns))
    h = np.cumsum(yaw,axis=1)
    pts = np.stack((lengths*np.cos(h),lengths*np.sin(h)),axis=2).cumsum(axis=1)
    audit = dict(reason='generated',elite_count=[e[2] for e in estimates],
                 elite_abs_yaw=raw.tolist(),levels=levels.tolist(),
                 steps_m=(spacing*lengths).tolist(),profiles=turns.tolist())
    return np.concatenate((p[None],pts)).astype(np.float32),audit
