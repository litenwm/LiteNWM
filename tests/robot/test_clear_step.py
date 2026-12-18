"""A blocked arc can be replaced only by a fresh, separately admitted H1."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from v70_clear_step import alternative, departure
from v70_tangent import local_points

CFG = SimpleNamespace(continuous_forward_arc=True, drive_tolerance_m=.025,
                      drive_steering_deadband_rad=.07, max_action_distance_m=.38)
POINTS = np.array([[-.12, -.39], [.85, .63]])
TURN = [.25, .03, .11]


def example():
    ok = np.ones((1, 4), dtype=bool)
    pool = dict(valid=ok.copy(), safe=ok.copy(), planning_safe=ok.copy(),
                energy=np.array([[-5., -.15, -.1, -.4]]),
                actions_h4=np.zeros((1, 4, 4, 3), dtype=np.float32))
    pool["actions_h4"][0, :, 0] = [[.20, 0., 0.], [.21, .004, .02],
                                    [.26, 0., 0.], [.24, .03, .12]]
    return dict(abstained=False, live_execution_gate_filter_enabled=True,
                mirror_consensus={"source": "direct"}, fixed=pool)


def test_alternative_is_exact_approved_candidate_only():
    r = example()
    first, log = alternative(r, POINTS, TURN, CFG)
    assert log["slot"] == 1 and first.shape == (1, 3)
    assert np.array_equal(first[0], r["fixed"]["actions_h4"][0, 1, 0])
    r["mirror_consensus"]["source"] = "mirrored"
    second, _ = alternative(r, POINTS * [1, -1], np.array(TURN) * [1,-1,-1], CFG)
    assert np.array_equal(first * [1,-1,-1], second)


@pytest.mark.parametrize("gate", ["valid", "planning_safe", "safe"])
def test_all_gates_are_required(gate):
    r = example()
    r["fixed"][gate][0,1] = False
    _, info = alternative(r, POINTS, TURN, CFG)
    assert info["slot"] == 2
    r["fixed"][gate][0,2] = False
    assert alternative(r, POINTS, TURN, CFG) is None


@pytest.mark.parametrize("key,value", [
    ("abstained", True), ("live_execution_gate_filter_enabled", False),
    ("directional_recovery", {"selected": True}), ("route_intent_direction", -1),
    ("fixed_pool_lateral_execution_authorized", True), ("strict_route_intent", True),
    ("mirror_consensus", {}), ("fixed", None),
])
def test_no_context_override(key, value):
    r = example()
    r[key] = value
    assert alternative(r, POINTS, TURN, CFG) is None


@pytest.mark.parametrize("bad", [
    None, [], [[0., .32]], [[.22, .42]], [[-.1, .33]],
    [[-.10, .4], [.84,.10]], [[.35, .45]], [[.85, 1.]], [[float('nan'), .4]],
])
def test_decline_uncertain_departure(bad):
    cloud = None if bad is None else np.array(bad)
    assert not departure(cloud, .25, .07)


def test_reject_unusable_candidates_and_uncertain_cloud():
    r = example()
    r["fixed"]["energy"][0,1] = math.nan
    r["fixed"]["actions_h4"][0,2,0,1] = .12
    assert alternative(r, POINTS, TURN, CFG) is None
    sensor = SimpleNamespace(msg=object(), source=SimpleNamespace(fresh=lambda *_: False))
    assert local_points(sensor, 1., include_rear=True) is None
    assert alternative(example(), None, TURN, CFG) is None
    assert alternative(example(), POINTS, [.21, 0., 0.], CFG) is None


def test_search_uses_best_finite_score_across_rounds():
    r = example()
    more = example()["fixed"]
    more["energy"][0,2] = -.5
    r["rounds"] = [{"evaluation": more}]
    _, info = alternative(r, POINTS, TURN, CFG)
    assert info["pool"] == 1 and info["slot"] == 2
