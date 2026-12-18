"""Planning-layer comparisons use fixed gates and native frame actions."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
import v70_ltwm_direction as lt
from v70_mirror_consensus import plan_mirror_consensus


def config():
    return SimpleNamespace(continuous_forward_arc=True, continuous_forward_arc_max_vx=.24,
                           drive_min_wz=.35, turn_tolerance_rad=.05, drive_tolerance_m=.025,
                           max_action_distance_m=.38, continuous_forward_arc_max_yaw_rad=.27)


def branch(round_id=-1, energy=-2.0):
    actions = np.zeros((1, 5, 4, 3), np.float32)
    actions[..., 0] = .2
    actions[0, :, :, 1] = np.array([0, .03, -.03, .04, 0])[:, None]
    actions[..., 2] = actions[..., 1]
    points = actions[..., :2].cumsum(axis=2) * 4
    ok = np.ones((1, 5), dtype=bool)
    pool = dict(candidates=points, actions_h4=actions, energy=np.array([[-8., energy, -.8, -.7, -.9]]),
                safe=ok.copy(), planning_safe=ok.copy(), valid=ok.copy())
    res = dict(abstained=False, archive_source_round=round_id, archive_source_candidate=1,
               archive_energy=energy, selected_actions_h4=actions[0, 1], reference_intent_guard={},
               selected_waypoints=points[0, 1], selected_first_action=actions[0, 1, 0])
    if round_id == -1:
        res["fixed"] = pool
    elif round_id == 0:
        res["rounds"] = [dict(iteration=0, evaluation=pool)]
    else:
        res["support_recovery"] = dict(selected=True, evaluation=pool)
    return res, pool


@pytest.mark.parametrize("round_id", [-1, 0, 3])
def test_best_in_sector_and_slot_zero(round_id):
    a, pool = branch(round_id)
    opts = lt.representatives([a], .25, .06)
    assert [(o.index, o.sector) for o in opts] == [(1, 1), (4, 0), (2, -1)]
    pool["energy"][0, 4] = np.inf
    assert len(lt.representatives([a], .25, .06)) == 2


@pytest.mark.parametrize("gate", ["safe", "planning_safe", "valid"])
def test_no_reinstatement(gate):
    a, pool = branch()
    pool[gate][0, 2] = False
    assert all(o.index != 2 for o in lt.representatives([a], .25, .06))


def test_reflection_does_not_duplicate_sectors():
    a, _ = branch()
    b, _ = branch(0, -1.5)
    opts = lt.representatives([a, b], .25, .06)
    assert [(o.view, o.index, o.sector) for o in opts] == [(0, 1, 1), (1, 1, -1), (0, 4, 0)]
    assert lt.representatives([dict(abstained=True)], .25, .06) == []


def distances():
    d = np.ones((2, 3, 3, 4))
    d[:, :, 1] = .8
    return d


def test_preference_must_survive_endpoint_member_and_view_disagreement():
    d = distances()
    assert lt.vote(d) == 1
    assert lt.vote(d[::-1, ::-1, [0, 2, 1], :]) == 2
    for index in [(0, slice(None), 1), (slice(None), 0, 1), (..., 1, -1)]:
        changed = d.copy()
        changed[index] = 1.1
        assert lt.vote(changed) == 0
    d[..., 1, :] = 1.
    assert lt.vote(d) == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_distances_never_win(bad):
    d = distances()
    d[0, 0, 0, 0] = bad
    assert lt.vote(d) == 0


def test_mirror_selection_preserves_candidate_and_inputs(monkeypatch):
    a, _ = branch()
    b, _ = branch(0, -1.5)
    seq = iter([a, b])
    monkeypatch.setattr(lt, "predict", lambda *_: distances())
    monkeypatch.setitem(sys.modules, "v70_persistent_planner_fast",
                        SimpleNamespace(SPACING_M=.25, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M=.06))
    im = Image.new("RGB", (8, 8))
    out = plan_mirror_consensus(SimpleNamespace(plan=lambda **k: next(seq)), observations=[im],
                                goal_image=im, poses=[], ltwm_direction=True, direction_config=config())
    assert out["mirror_consensus"]["source"] == "mirrored"
    assert out["archive_energy"] == -1.5
    assert out["archive_source_round"] == 0
    assert out["selected_waypoints"][-1, 1] < 0
    assert b["selected_waypoints"][-1, 1] > 0
    assert np.array_equal(out["selected_actions_h4"][0], out["selected_first_action"])
    assert out["selected_first_action"][2] < 0


@pytest.mark.parametrize("kw", [dict(mode="off"), dict(mode="fallback"), dict(route_intent_direction=1),
                                dict(ltwm_direction=False), dict(neutral_taught_route=True)])
def test_skip_ineligible_inputs(kw):
    a, _ = branch()
    im = Image.new("RGB", (4, 4))
    out = plan_mirror_consensus(SimpleNamespace(plan=lambda **k: a), observations=[im], poses=[],
                                goal_image=im, **dict({"ltwm_direction": True}, **kw))
    assert "ltwm_direction" not in out["mirror_consensus"]


@pytest.mark.parametrize("trt", [False, True])
def test_world_inputs_are_reflections_with_identical_goal_frame(trt):
    import torch
    calls = []
    def wm(history, actions):
        calls.append((int(history.item()), actions.clone()))
        return {"predicted_tokens": torch.ones(1, actions.shape[1], 4, 2, 2)}
    model = SimpleNamespace(ltwm_backend="tensorrt" if trt else "pytorch",
                            ltwm_members=[dict(wm=wm)]*3, device=torch.device("cpu"))
    results = [branch(energy=-2.+j*.5)[0] for j in range(2)]
    for j, result in enumerate(results):
        result["dino"] = dict(history_latent_tensor=torch.tensor(j),
                              goal_latent_tensor=torch.ones(1, 2, 2)*(1-2*j))
    opts = lt.representatives(results, .25, .06)
    out = lt.predict(model, results, opts)
    assert out.shape == (2, 3, 3, 4) and len(calls) == 6
    assert np.allclose(out[0], 0) and np.allclose(out[1], 2)
    assert calls[0][1].shape[1] == (17 if trt else 3)
    torch.testing.assert_close(calls[3][1], calls[0][1]*torch.tensor([1,-1,-1]))


@pytest.mark.parametrize("length_ratio,allowed", [(.50,False), (.85,True), (1.,True), (1.5,False)])
def test_length_check_symmetric(length_ratio, allowed):
    from dataclasses import replace
    opt = lt.representatives([branch()[0]], .25, .06)[0]
    other = replace(opt, actions=opt.actions * length_ratio)
    for opts in ([opt, other], [other, opt]):
        assert bool(lt.comparable_lengths(opts)[1][1]) == allowed


def test_no_extra_rollout_for_incomparable_candidates(monkeypatch):
    a, p = branch()
    p["actions_h4"][0, 1, :, :2] *= .25
    audit = dict(source="direct")
    assert lt.compare(None, [a], audit, .25, .06) is None
    assert audit["ltwm_direction"]["reason"] == "length_mismatch"


def test_incomparable_winner_cannot_displace_archive(monkeypatch):
    a, p = branch()
    p["actions_h4"][0, 4, :, :2] *= .25
    monkeypatch.setattr(lt, "predict", lambda *_: distances())
    audit = dict(source="direct")
    assert lt.compare(None, [a], audit, .25, .06, config()) is None
    meta = audit["ltwm_direction"]
    assert not meta["changed"] and meta["choice"] == 0 and meta["rejected_choice"] == 1


def arc_option(step, yaw):
    headings = np.cumsum(np.full(4, yaw))
    points = step * np.stack((np.cos(headings), np.sin(headings)), axis=-1).cumsum(axis=0)
    actions = np.tile([step*np.cos(yaw), step*np.sin(yaw), yaw], (4, 1))
    return lt.Option(0, 1, int(np.sign(yaw)), 0., points, actions)


@pytest.mark.parametrize("sign", [-1, 1])
def test_arc_demand_uses_live_stride_and_controller_limits(sign):
    c = config()
    short = arc_option(.08, sign*.18)
    long = arc_option(.25, sign*.18)
    assert not lt.arc_envelope(short, c)["compatible"]
    assert lt.arc_envelope(long, c)["compatible"]
    c.continuous_forward_arc_max_yaw_rad = .1
    assert not lt.arc_envelope(long, c)["compatible"]
    assert lt.arc_envelope(arc_option(.25, 0), c)["compatible"]


def test_no_config_retains_original_without_rollout():
    a, _ = branch()
    audit = dict(source="direct")
    assert lt.compare(None, [a], audit, .25, .06) is None
    assert audit["ltwm_direction"]["reason"] == "arc_envelope"


def test_incompatible_winner_cannot_be_executed(monkeypatch):
    a, _ = branch()
    opts = [arc_option(.08, yaw) for yaw in (0., .18, -.02)]
    from dataclasses import replace
    opts[0] = replace(opts[0], energy=a["archive_energy"])
    monkeypatch.setattr(lt, "representatives", lambda *_: opts)
    monkeypatch.setattr(lt, "predict", lambda *_: distances())
    audit = dict(source="direct")
    assert lt.compare(None, [a], audit, .25, .06, config()) is None
    meta = audit["ltwm_direction"]
    assert meta["reason"] == "arc_envelope" and meta["choice"] == 0
    assert meta["rejected_choice"] == 1 and not meta["changed"]


def test_random_forward_caps_bound_both_turn_signs():
    from dataclasses import replace
    rng = np.random.default_rng(723)
    o = arc_option(.25, 0)
    for _ in range(100):
        headings = np.cumsum(rng.uniform(-.27, .27, size=4))
        pts = np.stack((np.cos(headings), np.sin(headings)), axis=-1).cumsum(axis=0)
        check = lt.arc_envelope(replace(o, points=pts), config())
        assert check["compatible"] and np.isclose(check["limit_rad"], 2.5*.27)


@pytest.mark.parametrize("count", [2, 3])
def test_paired_views_equal_sequential_for_distinct_goals_and_actions(count):
    import torch
    calls = []
    def member(weight):
        def wm(history, actions):
            calls.append(tuple(actions.shape))
            # Different views, goals, ensemble members, actions and step indices.
            future = history[:, -1, None, None] + weight * actions.unsqueeze(-2)
            return {"predicted_tokens": future}
        return {"wm": wm}
    planner = SimpleNamespace(ltwm_backend="pytorch_bf16", device=torch.device("cpu"),
                              ltwm_members=[member(i) for i in (1, 2, 3)])
    results = [branch(energy=-2.+j*.5)[0] for j in range(2)]
    g = torch.Generator().manual_seed(124)
    for result in results:
        result["dino"] = dict(history_latent_tensor=torch.randn(1,4,2,3,generator=g),
                              goal_latent_tensor=torch.randn(1,2,3,generator=g))
    opts = lt.representatives(results, .25, .06)[:count]
    assert {o.view for o in opts} == {0, 1}
    for o in opts:
        o.actions[:,1] *= np.arange(1,5)
    before = [o.actions.copy() for o in opts]
    expected = lt._predict_sequential(planner, results, opts)
    assert calls == [(1,count,4,3)] * 6
    calls.clear()
    actual = lt.predict(planner, results, opts)
    assert calls == [(2,count,4,3)] * 3
    assert actual.shape == (2,3,count,4)
    np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=0)
    assert lt.vote(actual) == lt.vote(expected)
    for old, opt in zip(before, opts):
        np.testing.assert_array_equal(old, opt.actions)


def test_batch_never_silently_broadcasts_missing_view():
    import torch
    opts = lt.representatives([branch()[0]], .25, .06)
    planner = SimpleNamespace(ltwm_backend="pytorch_bf16", device=torch.device("cpu"),
        ltwm_members=[dict(wm=lambda h, a: {"predicted_tokens": torch.ones(1,3,4,2,3)})])
    result = dict(dino=dict(history_latent_tensor=torch.ones(1,4,2,3),
                            goal_latent_tensor=torch.ones(1,2,3)))
    with pytest.raises(ValueError, match="paired-view"):
        lt.predict(planner, [result, result], opts)
