from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
import v70_curve_timing as timing
import v70_ltwm_direction as ltwm


def actions(side=1):
    h = np.array([.04, .16, .13, -.06]) * side
    return np.stack((.23*np.cos(h), .23*np.sin(h), h), axis=1)


@pytest.mark.parametrize("side", [-1, 1])
def test_equal_travel_and_net_heading(side):
    a = actions(side)
    original, earlier = timing.candidates(a, .22 * side)
    assert earlier[0, 2] == pytest.approx(.22 * side)
    np.testing.assert_allclose(original, a)
    np.testing.assert_allclose(np.linalg.norm(earlier[:, :2], axis=1), .23)
    assert earlier[:, 2].sum() == pytest.approx(original[:, 2].sum())
    np.testing.assert_array_equal(earlier[-1], original[-1])
    assert timing.candidates(a, side * .42) is None
    assert timing.candidates(a, side * .02) is None
    assert timing.candidates(a, np.nan) is None
    assert timing.candidates(a[:3], side * .12) is None
    a[0, 0] = -.1
    assert timing.candidates(a, .22 * side) is None


@pytest.mark.parametrize("delta,expected", [
    ([[-1,-1,1],[-1,1,-1]], "early"),
    ([[1,1,-1],[1,-1,1]], "later"),
    ([[1,1,-1],[-1,-1,-1]], "split"),
    ([[0,0,-1],[0,0,-1]], "split"),
    ([[np.nan,1,1],[1,1,1]], "unavailable"),
])
def test_majority_in_both_views(monkeypatch, delta, expected):
    d = np.zeros((2,3,2,4))
    d[:,:,1] = np.array(delta)[:,:,None]
    monkeypatch.setattr(ltwm, "predict", lambda *args: d)
    result = timing.vote(None, None, actions(), .15)
    assert result["decision"] == expected
    result["request"] = .15
    assert timing.supports(result, .16, .03) == (expected == "early")
    assert not timing.supports(result, .22, .03)
    assert not timing.supports(result, -.15, .03)
    assert not timing.supports(None, .15, .03)


@pytest.mark.parametrize("key", ["motion_prefetch", "settle_prefetch",
                                  "operator_visual_hint", "operator_direction_prior",
                                  "visual_recheck_only"])
def test_no_probe_when_ineligible(key):
    job = SimpleNamespace(motion_prefetch=False, settle_prefetch=False,
                          operator_visual_hint=None, operator_direction_prior=0,
                          visual_recheck_only=False, prior_bend=object())
    setattr(job, key, True)
    assert timing.assess(None, job, {}, None, None, 0, 0) is None
