"""Only skipped negative paired decisions may save a second LTWM evaluation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
import v70_amplitude as amp
from v70_phases import shortlist


def view(cost, mask, energy):
    return {"raw_ltwm_features": cost[0].reshape(1, 17, 8),
            "planning_safe": mask[:1], "energy": energy[:1]}


def test_pruning_implies_no_admission(monkeypatch):
    monkeypatch.setenv("V70_LAZY_TURN_PAIR", "1")
    rng = np.random.default_rng(2804)
    skips = 0
    for i in range(1200):
        c = rng.standard_normal((2, 17, 2, 4)).astype(np.float32)
        if i % 3 == 0:
            c = (1 + c * np.float32(1.e-7)).astype(np.float32)
        if i % 3 == 1:
            c = c.round()
        m = rng.random((2, 17)) > .2
        e = rng.random((2, 17))
        e[rng.random(e.shape) < .05] = np.inf
        if amp.first_view_rejects(view(c, m, e)):
            skips += 1
            slots = []
            assert amp.choose(c.astype(float), m, e, 0, robust=True, eligible=slots) is None
            assert not slots
            for sign in (-1, 1):
                assert shortlist(c.astype(float), m, e, sign) == []
    assert skips > 0


@pytest.mark.parametrize("offset", [0, 7])
def test_both_signs_and_second_view_veto(monkeypatch, offset):
    monkeypatch.setenv("V70_LAZY_TURN_PAIR", "1")
    c = np.ones((2, 17, 2, 4), np.float32)
    c[:, [4+offset, 6+offset, 7+offset]] = 0.5
    c[:, 4+offset] = 0
    e = np.ones((2, 17))
    m = np.ones((2, 17), bool)
    assert not amp.first_view_rejects(view(c, m, e))
    assert amp.choose(c.astype(float), m, e, 0, robust=True) == 4 + offset
    assert shortlist(c.astype(float), m, e, -1 if offset else 1)[0] == 4 + offset
    c[1] = 1.
    assert not amp.first_view_rejects(view(c, m, e))
    assert amp.choose(c.astype(float), m, e, 0, robust=True) is None
    assert not shortlist(c.astype(float), m, e, -1 if offset else 1)


def test_lazy_bypass_and_nonfinite_fallback(monkeypatch):
    c = np.ones((2, 17, 2, 4), np.float32)
    pool = view(c, np.ones((2, 17), bool), np.ones((2, 17)))
    calls = []
    def fake(planner, state, poses, curves):
        calls.append(state)
        return pool
    monkeypatch.setattr(amp, "evaluate", fake)
    for value, expected in (("1", [1]), ("0", [1, 2])):
        monkeypatch.setenv("V70_LAZY_TURN_PAIR", value)
        calls.clear()
        amp.evaluate_turn_pair(None, 1, 2, None, None, np.zeros((16, 4, 2)))
        assert calls == expected
    monkeypatch.setenv("V70_LAZY_TURN_PAIR", "1")
    c[0, 4, 0, 0] = np.nan
    assert not amp.first_view_rejects(pool)
