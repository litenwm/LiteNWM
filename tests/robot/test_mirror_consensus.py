"""Mirror consensus: reflection, symmetric choice and directional skip."""
from pathlib import Path
import math
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "deploy/v70_go2_orin"), str(ROOT / "src"), str(ROOT)]
from v70_mirror_consensus import (choose, mirror_image, mirror_poses,  # noqa: E402
                                  plan_mirror_consensus, reflect_result)
from v70_pose_features import PoseSample  # noqa: E402

ABSTAIN = {"abstained": True, "archive_energy": math.inf,
           "selected_actions_h4": np.zeros((4, 3), np.float32)}


def selection(y, yaw, energy):
    actions = np.tile(np.array([0.2, y, yaw], np.float32), (4, 1))
    return {"abstained": False, "archive_energy": energy, "selected_actions_h4": actions,
            "selected_first_action": actions[0].copy(),
            "selected_waypoints": np.cumsum(actions[:, :2], axis=0) / 0.25}


class FakePlanner:
    """Returns a right turn for the original image and a weaker left turn otherwise."""

    def __init__(self, direct, mirrored):
        self.results, self.calls = [direct, mirrored], []

    def plan(self, **kwargs):
        self.calls.append(kwargs)
        return dict(self.results[len(self.calls) - 1])


def test_reflection_flips_only_lateral_components():
    r = selection(0.02, 0.1, -0.3)
    m = reflect_result(r)
    assert np.allclose(m["selected_actions_h4"][:, 0], r["selected_actions_h4"][:, 0])
    assert np.allclose(m["selected_actions_h4"][:, 1:], -r["selected_actions_h4"][:, 1:])
    assert np.allclose(m["selected_waypoints"][:, 1], -r["selected_waypoints"][:, 1])
    assert r["selected_first_action"][1] > 0  # input is not mutated


def test_mirrored_odometry_and_image():
    p = mirror_poses([PoseSample(1.0, 2.0, 3.0, 0.4)])[0]
    assert (p.receive_time, p.x, p.y, p.yaw) == (1.0, 2.0, -3.0, -0.4)
    image = Image.new("RGB", (3, 1))
    image.putpixel((0, 0), (9, 9, 9))
    assert mirror_image(image).getpixel((2, 0)) == (9, 9, 9)


def test_choice_is_lower_energy_and_symmetric():
    a, b = selection(0.0, -0.1, -0.2), selection(0.0, 0.1, -0.5)
    picked, audit = choose(a, b, "consensus")
    assert audit["source"] == "mirrored" and picked is b
    picked, audit = choose(b, a, "consensus")
    assert audit["source"] == "direct" and picked is b
    assert choose(ABSTAIN, a, "fallback")[1]["source"] == "mirrored"
    assert choose(ABSTAIN, dict(ABSTAIN), "consensus")[1]["source"] == "direct"


def test_fallback_plans_mirror_only_after_abstention():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    planner = FakePlanner(selection(0.0, -0.1, -0.2), selection(0.0, 0.1, -0.9))
    out = plan_mirror_consensus(planner, observations=[image] * 4, goal_image=image,
                                poses=poses, mode="fallback")
    assert len(planner.calls) == 1 and out["mirror_consensus"]["source"] == "direct"
    planner = FakePlanner(dict(ABSTAIN), selection(0.0, 0.1, -0.2))
    out = plan_mirror_consensus(planner, observations=[image] * 4, goal_image=image,
                                poses=poses, mode="fallback")
    assert len(planner.calls) == 2 and out["mirror_consensus"]["source"] == "mirrored"
    assert out["selected_actions_h4"][0, 2] < 0  # mirrored left turn reflected to right


def test_directional_context_is_never_mirrored():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    for key, value in (("route_intent_direction", -1), ("strict_route_intent", True),
                       ("allow_taught_path_support_recovery", True),
                       ("fixed_pool_lateral_execution_authorized", True)):
        planner = FakePlanner(dict(ABSTAIN), selection(0.0, 0.1, -0.2))
        out = plan_mirror_consensus(planner, observations=[image] * 4, goal_image=image,
                                    poses=poses, mode="consensus", **{key: value})
        assert len(planner.calls) == 1, key
        assert out["mirror_consensus"]["skipped_for_directional_context"] == [key]


def test_long_route_mirrors_only_unsigned_support():
    im = Image.new("RGB", (16, 16))
    poses = [PoseSample(i, 0., 0., 0.) for i in range(4)]
    for direction in (-1, 0, 1):
        planner = FakePlanner(dict(ABSTAIN), selection(0., .1, -.2))
        result = plan_mirror_consensus(
            planner, mode='consensus', observations=[im]*4, goal_image=im,
            poses=poses, neutral_taught_route=True, route_intent_direction=direction,
            allow_taught_path_support_recovery=True)
        assert result["mirror_consensus"]["mirrored_evaluated"] == (direction == 0)
        assert len(planner.calls) == (1 if direction else 2)


def test_confirmed_center_retains_unsigned_permission_in_both_views():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    planner = FakePlanner(dict(ABSTAIN), selection(.0, .2, -.3))
    out = plan_mirror_consensus(
        planner, observations=[image]*4, goal_image=image, poses=poses, mode="consensus",
        centered_visual=True, fixed_pool_lateral_execution_authorized=True,
    )
    assert len(planner.calls) == 2
    assert all(call['fixed_pool_lateral_execution_authorized'] for call in planner.calls)
    assert out["mirror_consensus"]["centered_visual_pair"]
    assert out["selected_first_action"][2] < 0


def test_centered_switch_does_not_override_other_restrictions():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    for mode, extra in [
        ("consensus", dict(route_intent_direction=1)),
        ("consensus", dict(route_intent_direction=-1)),
        ("consensus", dict(strict_route_intent=True)),
        ("consensus", dict(allow_directional_recovery=True)),
        ("consensus", dict(allow_taught_path_support_recovery=True)),
        ("off", {}),
    ]:
        planner = FakePlanner(dict(ABSTAIN), selection(.0, .2, -.3))
        out = plan_mirror_consensus(
            planner, observations=[image]*4, goal_image=image, poses=poses, mode=mode,
            centered_visual=True, fixed_pool_lateral_execution_authorized=True, **extra,
        )
        assert len(planner.calls) == 1
        assert out['abstained']


def test_centered_fallback_keeps_accepted_plan_without_extra_inference():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    for mode in ("fallback", "consensus"):
        for sign in (-1, 0, 1):
            direct = selection(.0, sign * .1, -.2)
            planner = FakePlanner(direct, selection(.0, .2, -.9))
            result = plan_mirror_consensus(
                planner, observations=[image]*4, goal_image=image, poses=poses,
                mode=mode, centered_visual=True, fixed_pool_lateral_execution_authorized=True,
            )
            assert len(planner.calls) == 1
            assert np.array_equal(result["selected_actions_h4"], direct["selected_actions_h4"])
            assert result["mirror_consensus"]["source"] == "direct"


def test_centered_fallback_preserves_double_abstention():
    image = Image.new("RGB", (4, 4))
    poses = [PoseSample(i, 0.0, 0.0, 0.0) for i in range(4)]
    for mode in ("fallback", "consensus"):
        planner = FakePlanner(dict(ABSTAIN), dict(ABSTAIN))
        result = plan_mirror_consensus(
            planner, observations=[image]*4, goal_image=image, poses=poses, mode=mode,
            centered_visual=True, fixed_pool_lateral_execution_authorized=True,
        )
        assert len(planner.calls) == 2
        assert result["abstained"]
        assert not np.any(result["selected_actions_h4"])
