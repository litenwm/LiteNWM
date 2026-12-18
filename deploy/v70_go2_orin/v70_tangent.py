"""Choose a nearby bearing only when the approved stride risks losing forward clearance."""
import math
import numpy as np

def local_points(sensor,now, *, include_rear=False):
    if sensor.msg is None or not sensor.source.fresh(now,.50):
        return None
    from sensor_msgs_py import point_cloud2
    try:
        raw=point_cloud2.read_points(sensor.msg,field_names=("x","y","z"),skip_nans=False)
        if isinstance(raw,np.ndarray) and raw.dtype.names:
            pts=np.column_stack([raw[axis].ravel() for axis in ('x','y','z')])
        else:
            pts=np.asarray(list(raw),dtype=np.float32)
        if pts.ndim!=2 or pts.shape[1]!=3:
            return None
        x,y,z=pts.T
        good=np.isfinite(pts).all(axis=1)
        floor=z[good & (x>=.30)&(x<=1.50)&(abs(y)<=.45)&(z>=-.60)&(z<=.10)]
        if len(floor)<30:return None
        level=np.median(floor)
        if np.count_nonzero(abs(floor-level)<=.05)<30:return None
        candidates = (z-level>=.08)&(z-level<=.60)
        import os
        if os.environ.get("V70_FLOOR_REVIEW") == "1":
            from v70_floor_support import lower_floor
            subset=pts[good & (x>=.30)&(x<=1.50)&(abs(y)<=.45)&(z>=-.60)&(z<=level-.08)]
            lower=lower_floor(subset,level)
            if lower is not None:
                candidates |= (z-lower>=.08)&(z-lower<=.60)
        return pts[good & candidates & ((x>0.) | include_rear)&(x*x+y*y<1.3**2),:2]
    except (ValueError,TypeError,IndexError,KeyError,AssertionError,RuntimeError):
        return None

def propose(points,action,cfg):
    """Preserve a clear rotation disk for the next stride while approaching a blockage."""
    if points is None or not len(points) or not cfg.continuous_forward_arc:
        return None
    a=np.asarray(action,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or a[0]<=0 or not np.isfinite(points).all():
        return None
    from v70_closed_loop_core import fit_action_to_continuous_arc
    def fit(v):
        return fit_action_to_continuous_arc(v,continuous_arc_max_vx=cfg.continuous_forward_arc_max_vx,
            continuous_arc_min_wz=cfg.drive_min_wz,continuous_arc_turn_tolerance_rad=cfg.turn_tolerance_rad,
            continuous_arc_drive_tolerance_m=cfg.drive_tolerance_m,maximum_distance_m=cfg.max_action_distance_m,
            maximum_abs_yaw_rad=cfg.continuous_forward_arc_max_yaw_rad)[0]
    v=fit(a)
    d=math.hypot(*v[:2])
    if d<=cfg.drive_tolerance_m or math.hypot(*a[:2])>cfg.max_action_distance_m+1e-6:return None
    cap=cfg.continuous_forward_arc_max_yaw_rad
    bound=float(fit([d*math.cos(cap),d*math.sin(cap),cap])[2])
    dead=cfg.drive_steering_deadband_rad
    if not dead<bound<=cap+1e-6:return None
    nominal=float(v[2]) if abs(v[2])>dead else 0.
    x,y=points.T
    dist=np.hypot(x,y)
    if (dist<.48).any() or ((dist<.65)&(abs(y)<=.32)).any():return None
    # Limit computation to the nearest return per narrow angular sector.
    if len(x)>1000:
        order=np.argsort(dist)
        _,pos=np.unique(np.round(np.arctan2(y[order],x[order])*360),return_index=True)
        x,y=points[order[pos]].T
    angles=np.r_[nominal,np.linspace(-bound,bound,13)]
    angles[abs(angles)<=dead]=0.
    # At the stride endpoint, project each return onto the new heading.
    # Preserve clearance for the next turn even where translation alone fits.
    s=np.linspace(0.,d,9)
    h=angles[:,None]*s/d
    dx=x-s[:,None]*np.sinc(h[:,:,None]/np.pi)
    dy=y-s[:,None]*np.sinc(h[:,:,None]/(2*np.pi))*np.sin(.5*h[:,:,None])
    ranges=np.hypot(dx,dy)
    lateral=dy*np.cos(h[:,:,None])-dx*np.sin(h[:,:,None])
    ahead=dx*np.cos(h[:,:,None])+dy*np.sin(h[:,:,None])
    admissible=~((ranges<.65)&(abs(lateral)<=.32)&(ahead>=0)).any(axis=(1,2))
    body=ranges.min(axis=(1,2))
    admissible &= body>=.48
    ray=np.hypot(np.minimum(0.,ahead[:,-1]),lateral[:,-1]).min(axis=1)
    if admissible[0] and ray[0]>=.32:return None
    # Prefer minimum departure from the model. If a full tangent exceeds one
    # stride's steering limit, take the safest feasible partial correction.
    gap=np.minimum(ray,.48)
    if not admissible.any():return None
    best=gap[admissible].max()
    if best<=gap[0]+1.e-5:return None
    viable=admissible & (gap>=best-1.e-6)
    diff=np.abs(angles-nominal)
    pick=viable & (diff<=diff[viable].min()+1.e-6)
    if np.ptp(angles[pick])>1.e-6:return None
    i=np.flatnonzero(pick)[0]
    yaw=float(angles[i])
    return np.array([[d*math.cos(yaw),d*math.sin(yaw),yaw]],np.float32),dict(
        original_yaw=nominal,new_yaw=yaw,old_gap=float(ray[0]),new_gap=float(ray[i]),
        min_radius=float(body[i]),old_radius=float(body[0]))
