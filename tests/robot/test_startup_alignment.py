"""Startup steering must be symmetric, selective and bounded."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
from v70_startup_alignment import (  # noqa: E402
    StartupTarget, alignment_yaw, startup_bearing, visual_allows_alignment,
)


def scores(shift=4):
    direct = np.zeros((196, 196), dtype=np.float32)
    for r in range(4, 10):
        for c in range(4, 10):
            src = r * 14 + c
            direct[src, src + shift] = 0.9
    mirror = direct.reshape(14, 14, 14, 14)[:, ::-1, :, ::-1]
    return np.stack((direct, mirror.reshape(196, 196)))


def test_symmetric_direction_and_center_deadband():
    pair = scores()
    right = startup_bearing(pair)
    assert right["valid"] and right["bearing_rad"] < 0
    assert startup_bearing(pair[::-1])["bearing_rad"] == -right["bearing_rad"]
    assert not startup_bearing(scores(0))["valid"]
    assert not startup_bearing(scores(3))["valid"]
    assert startup_bearing(scores(3), continuing=True)["valid"]
    assert not startup_bearing(np.repeat(pair[:1], 2, axis=0))["valid"]


def test_ambiguous_and_collapsed_patches_abstain():
    pair = scores()
    pair[0, :, 0] = 0.89
    assert not startup_bearing(pair)["valid"]
    pair[0, :, 13] = 1
    assert not startup_bearing(pair)["valid"]
    assert not startup_bearing(scores() * 0.05)["valid"]
    assert not startup_bearing(np.zeros((2, 14, 14)))["valid"]
    assert not startup_bearing(np.full_like(pair, np.nan))["valid"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_bounded_turn_and_contradictory_plan_veto(sign):
    def turn(action=(0.2, 0, 0), endpoint=0, remaining=None):
        return alignment_yaw(action, {"valid": True, "bearing_rad": sign * 0.50},
                             endpoint_y=endpoint, remaining=remaining, limit=0.27)
    assert turn() == sign * 0.27
    assert turn(remaining=sign * 0.12) == sign * 0.12
    assert turn(remaining=sign * 0.05) is None
    assert turn(remaining=-sign * 0.18) is None
    assert turn(remaining=float("nan")) is None
    assert turn(endpoint=-sign * 0.12) is None
    assert turn((0.2, 0, -sign * 0.1)) is None
    assert turn((0.2, -sign * 0.04, 0)) is None
    assert turn((0.2, 0, sign * 0.29)) is None
    assert turn((-0.2, 0, 0)) is None
    assert turn((0, 0, 0)) is None


def test_second_observation_requires_fresh_same_goal_and_interlock():
    target = StartupTarget(0.5, "goal", "first", 1)
    job = dict(sequence=1, goal_sha256="goal", image_sha256=("second",),
               interlock_generation=1)
    assert target.can_continue(SimpleNamespace(**job))
    for key, value in [("sequence", 2), ("goal_sha256", "other"),
                       ("image_sha256", ("first",)), ("interlock_generation", 2)]:
        assert not target.can_continue(SimpleNamespace(**{**job, key: value}))


def test_visual_conflict_and_center_are_never_overridden():
    one = dict(valid=True, reason="insufficient_lateral_consensus", consensus_count=1)
    assert not visual_allows_alignment(one, continuing=False)
    assert visual_allows_alignment(one, continuing=True)
    for cue in [dict(one, opposing_count=1), dict(one, direction=1),
                dict(valid=True, reason="four_frame_center_consensus"),
                dict(valid=False, reason="estimator_exception")]:
        assert not visual_allows_alignment(cue, continuing=True)
