"""Model-only refinement must not bypass any candidate or live guard."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/v70_go2_orin"))
from v70_turn_strength import refine
from v70_mirror_consensus import plan_mirror_consensus


def case(side=1):
    cfg = SimpleNamespace(continuous_forward_arc=True, continuous_forward_arc_max_vx=.24,
                          drive_min_wz=.35, turn_tolerance_rad=.05, drive_tolerance_m=.025,
                          max_action_distance_m=.38, continuous_forward_arc_max_yaw_rad=.27)
    a = np.zeros((1,17,4,3),np.float32)
    a[...,0] = .2
    a[0,1:3,:,2] = side*np.array([[.02,.07,.07,.08],[.09,.06,.05,.04]])
    yaw = a[...,2].cumsum(axis=2)
    p = np.stack((np.cos(yaw),np.sin(yaw)),axis=-1).cumsum(axis=2)*.8
    mask = np.zeros((1,17),bool)
    mask[0,:3] = True
    pool = {k:mask.copy() for k in ('planning_safe','safe','majority_support','valid')}
    x = np.ones((1,17,112),np.float32)
    x[0,0,:8] = .1
    x[0,2,:8] = .5
    pool.update(actions_h4=a, candidates=p, energy=np.arange(17)[None].astype(float),raw_ltwm_features=x)
    result = dict(abstained=False, archive_source_round=-1,archive_source_candidate=1,
                  archive_energy=1.,selected_actions_h4=a[0,1],selected_waypoints=p[0,1],
                  reference_intent_guard={},fixed=pool)
    return cfg, result, pool


@pytest.mark.parametrize("side", [-1,1])
@pytest.mark.parametrize("kind", ["fixed","round","recovery"])
def test_native_turn(side, kind):
    cfg,r,p = case(side)
    if kind == "round":
        r.update(archive_source_round=0,rounds=[dict(iteration=0,evaluation=p)])
    if kind == "recovery":
        r.update(archive_source_round=3,support_recovery=dict(selected=True,evaluation=p))
    changed, info = refine(r,cfg,.25,.06)
    assert info['changed'] and changed['archive_source_candidate']==2
    assert r['archive_source_candidate']==1
    assert changed['selected_first_action'][2]*side > .05
    assert changed['reference_intent_guard']['selected_endpoint_y_m']*side > 0
    assert np.array_equal(changed['selected_actions_h4'],p['actions_h4'][0,2])


@pytest.mark.parametrize("field", ['planning_safe','safe','majority_support','valid'])
def test_never_relax_masks(field):
    cfg,r,p = case()
    p[field][0,2] = False
    assert refine(r,cfg,.25,.06)[0] is None


@pytest.mark.parametrize("reason", ["center","opposite","reverse","long","tie","bad","abstain","hint","energy"])
def test_retain_incumbent(reason):
    cfg,r,p = case()
    if reason=="center": p['candidates'][0,1,-1,1]=0.
    if reason=="opposite": p['candidates'][0,2,:,1]*=-1
    if reason=="reverse": p['actions_h4'][0,2,1,2]=-.2
    if reason=="long": p['actions_h4'][0,2,:,0]=.35
    if reason=="tie": p['raw_ltwm_features'][0,2,7]=1.
    if reason=="bad": p['raw_ltwm_features'][0,2,0]=np.nan
    if reason=="abstain": r['abstained']=True
    if reason=="hint": r['route_intent_direction']=1
    if reason=="energy": r['archive_energy']=np.inf
    assert refine(r,cfg,.25,.06)[0] is None


def test_feature_layout():
    from planning.costs.latent import latent_trajectory_features
    import torch
    fut = torch.ones(1,17,4,3,2)
    frame = torch.ones(1,3,2)
    values, names = latent_trajectory_features(fut,frame,frame)
    assert values.shape[-1]==28
    assert list(names[:8])==[f'h{i}_{k}' for k in ('goal_nmse','goal_cosine') for i in range(1,5)]


@pytest.mark.parametrize("side", [-1,1])
def test_smoothing_preserves_stride_lengths_and_net_yaw(side):
    from v70_arc_probe import population
    h = side*np.array([0.,.1,.24,.41])
    p = np.stack((np.cos(h),np.sin(h)),axis=1).cumsum(0)
    a = population(p,.25,.05,.06)
    assert a.shape==(16,4,2)
    np.testing.assert_allclose(a[0],p,atol=1e-6)
    segments = np.diff(a,axis=1,prepend=np.zeros((16,1,2)))
    np.testing.assert_allclose(np.linalg.norm(segments,axis=-1),1.,atol=1e-6)
    theta = np.arctan2(segments[:,:,1],segments[:,:,0])
    np.testing.assert_allclose(theta[:,-1],h[-1],atol=1e-6)
    assert np.all(np.diff(side*theta[:,0])>0)


@pytest.mark.parametrize('yaw', [[0,0,0,0],[.15,.25,.35,.45],[0,.2,-.2,.4],[0,.1,.14,.17]])
def test_skip_straight_already_turning_or_inconsistent(yaw):
    from v70_arc_probe import population
    points = np.stack((np.cos(yaw),np.sin(yaw)),axis=1).cumsum(0)
    assert population(points,.25,.05,.06) is None


def test_ignore_directed_or_abstained_goals():
    cfg,r,_=case()
    planner = SimpleNamespace(plan=lambda **kw:r)
    out=plan_mirror_consensus(planner,observations=[],goal_image=None,poses=[],
                              mode='fallback',turn_config=cfg,route_intent_direction=1)
    assert 'turn_strength' not in out['mirror_consensus']
    assert out['archive_source_candidate']==1
    r['abstained']=True
    assert refine(r,cfg,.25,.06)[0] is None


def test_deadband_filters_challengers_only():
    from v70_arc_probe import steering_mask
    cfg=SimpleNamespace(turn_tolerance_rad=.05,drive_steering_deadband_rad=.07)
    first=np.zeros((1,7,3))
    first[0,:,2]=[0.,.01,.06,-.06,.07,.08,-.08]
    np.testing.assert_array_equal(steering_mask(first,cfg),[[True,True,False,False,False,True,True]])


def test_mirror_fallback_returns_actual_physical_sign():
    from PIL import Image
    cfg,r,p=case()
    a=dict(abstained=True)
    iterator=iter([a,r])
    planner=SimpleNamespace(plan=lambda **kw: next(iterator))
    im=Image.new("RGB",(32,32))
    out=plan_mirror_consensus(planner, observations=[im]*4, goal_image=im, poses=[],
                              mode="fallback", turn_config=cfg)
    assert out["mirror_consensus"]["source"]=="mirrored"
    assert out["mirror_consensus"]["turn_strength"]["changed"]
    assert out["selected_first_action"][2]<0
    assert out["selected_waypoints"][-1,1]<0
