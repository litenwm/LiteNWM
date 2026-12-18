"""Use the existing robot-frame sensor only to postpone an inside turn."""
from __future__ import annotations
import math
import numpy as np
from v70_sensor_freshness import SourceStampGuard,ros_stamp_ns


class Flank:
    def __init__(self):
        self.source=SourceStampGuard()
        self.msg=None

    def accept(self, msg, now):
        if self.source.observe(ros_stamp_ns(msg),now):
            self.msg=msg

    def blocked(self, now, sign, radius):
        if not self.source.fresh(now,.50) or self.msg is None:
            return None
        from sensor_msgs_py import point_cloud2
        try:
            raw=point_cloud2.read_points(self.msg,field_names=("x","y","z"),skip_nans=False)
            if isinstance(raw,np.ndarray) and raw.dtype.names:
                points=np.column_stack([raw[axis].ravel() for axis in ('x','y','z')])
            else:
                points=np.asarray(list(raw),dtype=np.float32)
            return blocked(points,sign,radius)
        except (ValueError,TypeError,IndexError,KeyError,AssertionError,RuntimeError):
            return None


def blocked(points,sign,radius):
    if (sign not in (-1,1) or not math.isfinite(radius) or radius<=0
            or points.ndim!=2 or points.shape[1]!=3):
        return None
    # Same ground sampling window as safe_bridge_core. This is only a
    # supplemental veto, never a positive authorization to move.
    x,y,z=points.T
    valid=np.isfinite(points).all(axis=1)
    floor=z[valid & (x>=.30) & (x<=1.50) & (np.abs(y)<=.45) & (z>=-.60) & (z<=.10)]
    if len(floor)<30:
        return None
    level=float(np.median(floor))
    if np.count_nonzero(np.abs(floor-level)<=.05)<30:
        return None
    lateral=sign*y
    # Inside of the turn must pass the robot body before starting the arc.
    half_width=.32
    inside=(lateral>=half_width)&(lateral<=radius+.48)&(x>=-half_width)&(x<=.65)
    return bool(np.any(valid & inside & (z-level>=.08) & (z-level<=.60)))


def postpone(cue,sensor,cfg,now):
    if not sensor or cue.get('mode')!='bend' or cue.get('count')!=1:
        return cue
    radius=cfg.continuous_forward_arc_max_vx/cfg.drive_min_wz
    wait=sensor.blocked(now,cue['sign'],radius)
    if wait is None:
        return dict(mode=None,flank='unavailable')
    if not wait:
        return dict(cue,flank='clear')
    return dict(mode='axis',sign=cue['sign'],anchor=cue['anchor'],count=1,flank='occupied')
