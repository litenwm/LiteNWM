"""Detect a lower ground surface with broad horizontal support."""
from __future__ import annotations
import math
from statistics import median

def lower_floor(candidates, original, *, tolerance=.05, minimum=30, min_rise=.08):
    """Offer only a lower estimate. Repeated returns in one cell get one vote."""
    if not math.isfinite(original) or len(candidates)<minimum:return None
    lower=[(x,y,z) for x,y,z in candidates if z<=original-min_rise]
    if len(lower)<minimum:return None
    width=2*tolerance
    if width<=0:return None
    cells={}
    for x,y,z in lower:
        key=(math.floor(x/width),math.floor(y/width))
        if key not in cells or z<cells[key]:cells[key]=z
    if len(cells)<12:return None
    center=median(cells.values())
    support=[(x,y) for (x,y),z in cells.items() if abs(z-center)<=tolerance]
    if len(support)<12:return None
    xs,ys=zip(*support)
    if max(xs)-min(xs)<4 or max(ys)-min(ys)<3:return None
    if sum(abs(z-center)<=tolerance for _,_,z in lower)<minimum:return None
    return float(center)
