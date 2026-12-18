"""Image-goal guidance invariants independent of any recorded navigation case."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
from v70_goal_profile import PROFILE_SCHEMA, validate_goal_visual_profile
from v70_visual_bearing import (
    CAMERA_HORIZONTAL_FOV_RAD, distinct_matches, estimate_goal_visual_bearing,
    valid_projection,
)


def weak_history():
    return [Image.new("RGB", (80, 80), (k, 0, 0)) for k in range(4)]


def shifted(left=False):
    scores = np.zeros((14, 14, 14, 14), dtype=np.float32)
    for y in range(4, 10):
        for x in range(4, 10):
            scores[y, x, y, x + 4] = 1.0
    pair = np.stack([scores, scores[:, ::-1, :, ::-1]]).reshape(2, 196, 196)
    return pair[::-1] if left else pair


@pytest.mark.parametrize("left", [True, False])
def test_patch_agreement_supplies_direction_without_scale(left):
    images = weak_history()
    r = estimate_goal_visual_bearing(
        images[0], images, patch_similarities=lambda a, b: shifted(left)
    )
    assert r["cue"] == "spatial_feature" and r["consensus_count"] == 2
    assert r["direction"] == (1 if left else -1)
    assert all("projected_area_fraction" not in f for f in r["frames"])


def test_opposed_or_repeated_views_cannot_confirm():
    images = weak_history()
    controls = iter([True, False])
    r = estimate_goal_visual_bearing(
        images[0], images, patch_similarities=lambda a, b: shifted(next(controls))
    )
    assert not r["direction"] and not r["valid"]
    for args in (dict(bearing_cue="feature_only"), {}):
        r = estimate_goal_visual_bearing(
            images[0], [images[0], images[1], images[2], images[2].copy()],
            patch_similarities=lambda *_: pytest.fail("duplicate view"), **args
        )
        assert not r["direction"]


def test_pose_compensation_precedes_agreement():
    images = weak_history()
    r = estimate_goal_visual_bearing(
        images[0], images, patch_similarities=lambda a, b: shifted(),
        observation_yaw_offsets_rad=(0, 0, CAMERA_HORIZONTAL_FOV_RAD / 2, 0)
    )
    assert not r["direction"]


def test_feature_only_and_legacy_profile():
    images = weak_history()
    r = estimate_goal_visual_bearing(
        images[0], images, bearing_cue="feature_only",
        patch_similarities=lambda *_: pytest.fail("geometry-only profile")
    )
    assert not r["direction"]
    roi = [0.15, 0.15, 0.85, 0.85]
    p = validate_goal_visual_profile(
        dict(schema=PROFILE_SCHEMA, goal_sha256="a"*64,
             target_roi_norm=roi, bearing_cue="profile_color"),
        goal_sha256="a"*64,
    )
    assert p["bearing_cue"] == "auto" and p["target_roi_norm"] == roi


@pytest.mark.parametrize("rgb", [(255, 0, 0), (255, 128, 0), (0, 0, 255), (0, 255, 0)])
def test_solid_color_alone_cannot_select_a_side(rgb):
    def block(x):
        im = Image.new("RGB", (160, 120))
        im.paste(rgb, (x, 50, x + 35, 98))
        return im
    r = estimate_goal_visual_bearing(block(63), [block(i) for i in range(13, 17)])
    assert not r["direction"]


def test_projection_rejects_reflections_folds_and_nonfinite_corners():
    quad = np.array([[0., 0.], [4., 1.], [5., 3.], [-1., 4.]])
    assert valid_projection(quad)
    assert not valid_projection(quad[::-1])
    assert not valid_projection(quad[[0, 2, 1, 3]])
    quad[0, 1] = np.nan
    assert not valid_projection(quad)


def test_spatially_collapsed_matches_do_not_multiply_support():
    desc = np.eye(12, dtype=np.float32)
    source = [cv2.KeyPoint(i, i, 1) for i in range(len(desc))]
    dest = [cv2.KeyPoint(1, 1, 1) for _ in source]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    assert len(distinct_matches(matcher, (source, desc), (dest, desc))) == 1
    assert len(distinct_matches(matcher, (source, desc), (source, desc))) == len(desc)


def test_geometric_match_retains_scale_and_counts_only_unique_frames():
    data = np.random.default_rng(42).integers(0, 255, size=(180, 220), dtype=np.uint8)
    target = Image.fromarray(data).convert("RGB")
    obs = [target.copy() for _ in range(4)]
    obs[-1].putpixel((0, 0), (0, 0, 0))
    r = estimate_goal_visual_bearing(
        target, obs, patch_similarities=lambda *_: pytest.fail("sufficient geometry")
    )
    assert r["valid_frame_count"] == 2
    assert r["frames"][-1]["projected_area_fraction"] == pytest.approx(1., abs=0.01)


@pytest.mark.parametrize("direction", [-1, 1])
def test_signed_angular_error_requires_fresh_consecutive_support(direction):
    from v70_visual_bearing import confirmed_bearing
    def vote(a):
        return dict(valid=True, direction=direction, bearing_rad=direction * a)
    assert confirmed_bearing([vote(.3), vote(.24), vote(.2)],direction) == pytest.approx(direction*.2)
    assert confirmed_bearing([vote(.1), vote(.25), vote(.31)],direction) == pytest.approx(direction*.25)
    for bad in (dict(valid=False), dict(vote(.2),direction=-direction),
                vote(float('nan')), vote(-.2), vote(1.5), dict(vote(.2),direction=0)):
        assert confirmed_bearing([vote(.24), vote(.18), bad], direction) is None
    assert confirmed_bearing([vote(.2)], direction) is None
    assert confirmed_bearing([dict(vote(.2),direction=-direction),vote(.2),vote(.3)],direction) is None


def test_rejected_angle_cannot_be_reinstated_by_model_recheck():
    from v70_turn_lookahead import model_bearing_yaw
    visual = dict(valid=True, direction=1, opposing_count=0, consensus_count=3,
                  observed_frame_count=4, bearing_rad=None,
                  frames=[dict(valid=True, direction=1, bearing_rad=.18)]*3)
    assert model_bearing_yaw((.2,0,0), dict(valid=True,bearing_rad=.32),visual,
                             endpoint_y=.15,direction=1,directions=(),limit=.27) is None
