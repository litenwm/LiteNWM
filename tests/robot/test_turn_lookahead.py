"""The execution-only lookahead requires independent, symmetric evidence."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
from v70_turn_lookahead import lookahead_yaw  # noqa: E402


POINTS = np.array([[.25, 0], [.45, .01], [.65, .08], [.80, .20]])
ACTION = [.25, 0, 0]


def evaluate(points=POINTS, action=ACTION, directions=(), sign=1, **overrides):
    visual = dict(valid=True, direction=sign, consensus_count=3, observed_frame_count=4, opposing_count=0,
                  center_x_norm=.5 - sign * .3)
    visual.update(overrides)
    return lookahead_yaw(action, points, visual, directions=directions,
                         min_offset=.18, tolerance=.05, deadband=.07, limit=.27)


@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_pursuit_and_saturation(sign):
    points = POINTS * [1, sign]
    assert evaluate(points, sign=sign) == pytest.approx(sign * .25 * .4 / .68)
    points[-1] = [.66, sign * .55]
    assert evaluate(points, sign=sign) == pytest.approx(sign * .27)
    assert evaluate(points, sign=-sign) is None


@pytest.mark.parametrize("kwargs", [
    dict(valid=False), dict(direction=0), dict(consensus_count=1), dict(consensus_count=2), dict(observed_frame_count=None),
    dict(opposing_count=1), dict(center_x_norm=.49), dict(center_x_norm=.84),
    dict(center_x_norm=np.nan), dict(directions=[0, -1]),
    dict(action=[.25, 0, .08]), dict(action=[.25, 0, -.08]),
    dict(action=[0, 0, 0]), dict(action=[.25, 0, np.nan]),
    dict(points=None), dict(points=POINTS[:3]), dict(points=POINTS * [1, 0]),
    dict(points=POINTS * [1, .1]), dict(points=POINTS * [1, .4]), dict(points=POINTS + [.1, 0]),
])
def test_no_change_without_corroboration(kwargs):
    assert evaluate(**kwargs) is None


@pytest.mark.parametrize("index,point", [
    (1, [.45, -.06]), (2, [.65, -.04]), (2, [.65, .25]),
    (3, [.1, .2]), (3, [.80, np.inf]),
])
def test_no_cut_across_counterturn_or_invalid_path(index, point):
    points = POINTS.copy()
    points[index] = point
    assert evaluate(points) is None


@pytest.mark.parametrize("direction", [1, -1])
def test_model_bearing_requires_agreement_and_respects_smaller_angle(direction):
    from v70_turn_lookahead import model_bearing_yaw

    visual = dict(valid=True, direction=direction, consensus_count=3,
                  observed_frame_count=4, opposing_count=0, bearing_rad=direction * .17)
    cue = dict(valid=True, bearing_rad=direction * .32)
    kwargs = dict(action=ACTION, cue=cue, visual=visual, endpoint_y=.12 * direction,
                  direction=direction, directions=[0, direction], limit=.27)
    assert model_bearing_yaw(**kwargs) == pytest.approx(direction * .17)
    for change in [
        dict(cue=dict(cue, valid=False)),
        dict(cue=dict(cue, bearing_rad=-direction * .32)),
        dict(visual=dict(visual, consensus_count=2)),
        dict(visual=dict(visual, opposing_count=1)),
        dict(visual=dict(visual, bearing_rad=np.nan)),
        dict(visual=dict(visual, direction=0)),
        dict(endpoint_y=-direction * .22),
        dict(directions=[-direction]),
        dict(action=[.25, 0, direction * .2]),
        dict(action=[.25, 0, -direction * .12]),
    ]:
        assert model_bearing_yaw(**{**kwargs, **change}) is None


def test_centered_goal_never_creates_a_turn_from_either_side():
    from v70_turn_lookahead import model_bearing_yaw

    # Even a strongly curved plan and a stale patch cue cannot turn a centered vote.
    for sign in (-1, 1):
        for offset in np.linspace(-.09, .09, 9):
            visual = dict(valid=True, direction=0, consensus_count=4, observed_frame_count=4,
                          opposing_count=0, center_x_norm=.5 + offset, bearing_rad=.1 * sign)
            assert evaluate(points=POINTS * [1, sign], **visual) is None
            assert model_bearing_yaw(
                ACTION, dict(valid=True, bearing_rad=.4 * sign), visual,
                endpoint_y=.4 * sign, direction=sign, directions=[], limit=.27,
            ) is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_model_bearing_accepts_only_consistent_geometric_frame_angles(direction):
    from v70_turn_lookahead import model_bearing_yaw
    frames = [dict(valid=True, direction=direction, bearing_rad=a * direction)
              for a in (0.16, 0.17, 0.21)]
    visual = dict(valid=True, direction=direction, consensus_count=3,
                  opposing_count=0, observed_frame_count=4, frames=frames)
    options = dict(endpoint_y=0.14*direction, direction=direction, directions=(), limit=0.27)
    cue = dict(valid=True, bearing_rad=direction * 0.31)
    assert model_bearing_yaw((.2, 0, 0), cue, visual, **options) == pytest.approx(.17*direction)
    frames[1]["bearing_rad"] *= -1
    assert model_bearing_yaw((.2, 0, 0), cue, visual, **options) is None
    frames.pop()
    assert model_bearing_yaw((.2, 0, 0), cue, visual, **options) is None
