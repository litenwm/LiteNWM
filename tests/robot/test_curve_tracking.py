"""Regression tests for symmetric two-plan curve tracking."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
from v70_curve_tracking import curve_request


def sample(previous=None, sign=1, **kw):
    seq = int(previous is not None)
    args = dict(key=(0, "goal", 1), sequence=seq, image=str(seq),
                pose=(.22 * seq, 0., 0.), action=[.22, 0, 0],
                points=np.array([[.22, 0], [.42, .03], [.61, .10], [.80, .22]]) * [1, sign],
                directions=(0, sign), deadband=.07, limit=.27)
    return curve_request(previous, **{**args, **kw})


@pytest.mark.parametrize("sign", [-1, 1])
def test_two_plans_and_motion_required(sign):
    obs, yaw = sample(sign=sign)
    assert obs and yaw is None
    _, yaw = sample(obs, sign)
    assert .07 < yaw * sign <= .27
    _, reduced = sample(obs, sign, pose=(.22, 0, .13 * sign))
    assert .07 < reduced * sign < yaw * sign
    assert sample(obs, -sign)[1] is None


@pytest.mark.parametrize("change", [
    dict(key=(1, "goal", 1)), dict(key=(0, "goal", 2)), dict(key=(0, "other", 1)),
    dict(sequence=2), dict(image="0"), dict(pose=(0, 0, 0)), dict(pose=(-.2, 0, 0)),
    dict(pose=(1, 0, 0)), dict(pose=(.2, 0, -.2)), dict(pose=(.2, 0, .6)),
    dict(directions=(1, -1)), dict(action=[.22, 0, -.15]), dict(action=[.22, 0, .27]),
    dict(points=[[.22, 0], [.42, -.05], [.6, .1], [.8, .3]]),
    dict(points=[[.22, 0], [.42, 0], [.64, 0], [.8, 0]]),
    dict(points=None), dict(points=np.full((4, 2), np.nan)), dict(action=[.3, 0, 0]),
])
def test_no_unsupported_turn(change):
    assert sample(sample()[0], **change)[1] is None


def test_wrap_uses_short_arc():
    a = sample(pose=(0, 0, math.pi - .05))[0]
    b = sample(a, pose=(-.22, 0, -math.pi + .05))[1]
    assert b == pytest.approx(sample(sample()[0], pose=(.22, 0, .10))[1])


@pytest.mark.parametrize("end,blocked", [((.4, 10), True), ((.4, 9), False), ((.2, 12), False)])
def test_progress_guard_requires_both_signals(end, blocked):
    a, _ = sample(metrics=(.2, 10))
    b, first = sample(a, metrics=(.3, 11))
    assert first is not None
    c, second = sample(b, metrics=end, sequence=2, image="2", pose=(.44, 0, 0))
    assert (second is None) == blocked
    _, resumed = sample(c, metrics=(.1, 8), sequence=3, image="3", pose=(.66, 0, 0))
    assert resumed is not None


def test_small_new_bend_cannot_start_tracking_but_can_continue():
    small = [[.22, 0], [.42, .02], [.61, .06], [.80, .14]]
    seed = sample()[0]
    untracked, yaw = sample(seed, points=small, tolerance=.05)
    assert yaw is None and not untracked.tracking
    tracking, yaw = sample(seed, tolerance=.05)
    assert yaw is not None
    _, continuation = sample(tracking, points=small, tolerance=.05, sequence=2,
                             image="2", pose=(.44, 0, .1))
    assert continuation is not None


def test_progress_requires_two_distinct_reduced_estimates():
    from v70_curve_tracking import update_progress
    key = (0, "a", 1)
    prev = None
    for seq, (value, ready) in enumerate([(15, False), (11, False), (10, True),
                                         (12, False), (8, False), (6, True)]):
        prev, valid = update_progress(prev, key, seq, value, 4)
        assert valid == ready
    for new_key in [(1, "a", 1), (0, "b", 1), (0, "a", 2)]:
        first, valid = update_progress(prev, new_key, 6, 7, 4)
        assert not valid and first.initial == 7
    assert not update_progress(prev, key, 7, 5, 4)[1]
    for invalid in (math.inf, math.nan, -1):
        assert update_progress(prev, key, 6, invalid, 4) == (None, False)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("turned", [-.03, .0, .06, .14, .2, .4])
def test_common_arc_only_shrinks_supported_yaw(sign, turned):
    obs = sample(sign=sign)[0]
    pose = (.22, 0., sign * turned)
    _, unrestricted = sample(obs, sign, pose=pose)
    cur, limited = sample(obs, sign, pose=pose, common_arc=True)
    if limited is not None:
        assert unrestricted is not None and sign * limited > 0
        assert abs(limited) <= abs(unrestricted)
        assert abs(limited) <= 2 * abs(cur.bearing) * .22 / cur.length
        assert abs(limited) <= 2 * abs(obs.bearing) * .44 / obs.length - turned
    if turned == 0:
        assert limited is not None and abs(limited) < abs(unrestricted)
    if turned == .4:
        assert limited is None
    assert sample(obs, -sign, common_arc=True)[1] is None
    assert sample(obs, sign, common_arc=True, sequence=2)[1] is None
