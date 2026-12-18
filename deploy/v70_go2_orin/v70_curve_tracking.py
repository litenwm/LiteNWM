"""Odometry-compensated pursuit of a bend seen in successive accepted plans."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Bend:
    key: tuple
    sequence: int
    image: str
    pose: tuple
    bearing: float
    length: float
    metrics: tuple = ()
    tracking: bool = False


def losing_progress(metrics):
    """Two successive visual regressions without net temporal progress."""
    if len(metrics) < 3:
        return False
    a, b, c = metrics[-3:]
    return a[0] < b[0] < c[0] and c[1] >= a[1]


def curve_request(previous, *, key, sequence, image, pose, action, points,
                  directions, deadband, limit, metrics=None, tolerance=0., common_arc=False):
    """Return (new observation, optional yaw). No old plan can steer alone."""
    a = np.asarray(action, dtype=float)
    w = np.asarray(points, dtype=float)
    if (w.shape != (4, 2) or a.shape != (3,) or not image
            or not np.isfinite(w).all() or not np.isfinite(a).all()
            or not np.isfinite(pose).all() or not 0 < deadband < limit
            or a[0] <= 0 or not np.allclose(w[0], a[:2], atol=1e-4)
            or not (np.diff(w[:, 0]) > 0).all()):
        return None, None
    bearing = math.atan2(w[-1, 1], w[-1, 0])
    sign = 1 if bearing > 0 else -1
    lateral = sign * w[:, 1]
    if (abs(bearing) < 2 * deadband or sign * a[2] < -deadband
            or sign * math.atan2(a[1], a[0]) < -deadband
            or any(d and d != sign for d in directions)
            or not 0 <= lateral[1] < lateral[2] < lateral[3]):
        return None, None

    # Chord to the endpoint subtends twice its bearing on a tangent circle.
    angle = abs(bearing)
    length = math.hypot(*w[-1]) * angle / math.sin(angle)
    if metrics is not None and not np.isfinite(metrics).all():
        return None, None
    history = () if metrics is None else (metrics,)
    current = Bend(key, sequence, image, pose, bearing, length, history)
    if (previous is None or previous.key != key or previous.sequence + 1 != sequence
            or previous.image == image or sign * previous.bearing <= 0):
        return current, None
    x, y, yaw = pose
    px, py, pyaw = previous.pose
    progress = math.hypot(x - px, y - py)
    turned = sign * math.remainder(yaw - pyaw, math.tau)
    if (not 0 < progress < previous.length or turned < -deadband
            or (x-px)*math.cos(pyaw) + (y-py)*math.sin(pyaw) <= 0):
        return current, None

    if metrics is not None:
        history = previous.metrics[-2:] + history
        current = Bend(key, sequence, image, pose, bearing, length, history)
        if losing_progress(history):
            return current, None

    step = math.hypot(*a[:2])
    # Use the previous tangent at the next stride end as a second estimate.
    # Limit catch-up to the fresh plan's curvature over two strides.
    fresh = 2 * angle * step / length
    # Starting an arc must leave a resolvable turn after the drive deadband.
    # Sustaining an observed arc needs only the original drive deadband.
    if not previous.tracking and fresh <= deadband + tolerance:
        return current, None
    remaining = (2 * abs(previous.bearing)
                 * min(1.0, (progress + step) / previous.length) - turned)
    if remaining <= deadband:
        return current, None
    target = min(limit, 2 * angle, 2 * fresh, (fresh + remaining) / 2)
    if common_arc:
        # The overlap of the two feasible yaw intervals is conservative.
        # A large residual in one plan cannot amplify the other plan.
        target = min(target, fresh, remaining)
    if target <= max(deadband, abs(a[2])):
        return current, None
    return Bend(key, sequence, image, pose, bearing, length, history, True), sign * target


@dataclass(frozen=True)
class Progress:
    key: tuple
    sequence: int
    initial: float
    latest: float


def update_progress(previous, key, sequence, temporal_distance, horizon):
    """Compare two successive estimates with the first fresh accepted plan.

    NoMaD temporal distance is in learned steps, not metres. The horizon is
    a conservative experimental margin, not a metric distance calibration.
    """
    if not (math.isfinite(temporal_distance) and temporal_distance >= 0 and horizon > 0):
        return None, False
    if previous is None or previous.key != key or sequence != previous.sequence + 1:
        return Progress(key, sequence, temporal_distance, temporal_distance), False
    delta = previous.initial - max(previous.latest, temporal_distance)
    return Progress(key, sequence, previous.initial, temporal_distance), delta >= horizon
