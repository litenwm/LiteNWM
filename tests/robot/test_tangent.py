import json,sys,os,math
from pathlib import Path
import numpy as np,pytest
from types import SimpleNamespace as NS
from v70_tangent import propose
cfg=NS(continuous_forward_arc=True,drive_steering_deadband_rad=.07,continuous_forward_arc_max_yaw_rad=.27,drive_min_wz=.35,continuous_forward_arc_max_vx=.24,drive_tolerance_m=.025,max_action_distance_m=.38,turn_tolerance_rad=.05)
@pytest.mark.parametrize('cloud',[None,[],[[1,.8]],[[.4,0]],[[.91,0]],[[.7,.22],[.7,-.22]],[[.71,.01]],[[.86,np.nan]],[[.13,.42]]])
def test_no_change(cloud):
    assert propose(None if cloud is None else np.asarray(cloud),[.26,0.,0.],cfg) is None
@pytest.mark.parametrize('bad',[[.26,np.nan,0.],[0.,0.,.15],[-.1,.2,.1],[.44,.0,.1],[.024,0.,0.]])
def test_bad(bad):
    assert propose(np.asarray([[.9,.22]]),bad,cfg) is None
@pytest.mark.parametrize('sign',[-1,1])
def test_rotation_margin(sign):
    action,info=propose(np.array([[1.2,sign*.22]]),[.26,0.,0.],cfg)
    assert action.shape==(1,3) and action[0,2]*sign<0 and abs(action[0,2])<=.27001
    assert info['old_gap']<.32 and info['new_gap']>=.48
    assert np.isclose(np.linalg.norm(action[0,:2]),.26)
def test_symmetry():
    gen=np.random.default_rng(37)
    edits=0
    for _ in range(1024):
        p=gen.uniform([.50,-.80],[1.2,.80],size=(3,2))
        d=gen.uniform(.05,.38)
        y=gen.uniform(-.27,.27)
        a=np.array([d*math.cos(y),d*math.sin(y),y])
        t=propose(p,a,cfg)
        u=propose(p*[1,-1],a*[1,-1,-1],cfg)
        assert (t is None)==(u is None)
        if t is None:continue
        edits+=1
        np.testing.assert_allclose(t[0]*[1,-1,-1],u[0],atol=1e-6)
        assert t[1]['min_radius']>=.48 and t[1]['new_gap']>t[1]['old_gap']
        assert np.isclose(np.linalg.norm(t[0][0,:2]),d,atol=.00011)
    assert edits>100
def test_cloud_age(monkeypatch):
    from fake_ros_runtime import PointCloud2,install
    from v70_flank import Flank
    from v70_tangent import local_points
    install(monkeypatch)
    sensor=Flank()
    assert local_points(sensor,1.) is None
    ground=[(x,y,-.4) for x in np.linspace(.35,1.35,13) for y in np.linspace(-.31,.31,9)]
    msg=PointCloud2(ground+[(1.1,.21,-.1)])
    sensor.accept(msg,1.)
    assert np.allclose(local_points(sensor,1.1),[[1.1,.21]])
    sensor.accept(msg,1.55)
    assert local_points(sensor,1.56) is None
    sensor.accept(PointCloud2(ground[:8]),2.)
    assert local_points(sensor,2.05) is None
def test_dense_floor_switch(monkeypatch):
    from fake_ros_runtime import PointCloud2,install
    from v70_flank import Flank
    from v70_tangent import local_points
    install(monkeypatch)
    sensor=Flank()
    ground=[(x,y,-.4) for x in np.linspace(.35,1.35,13) for y in np.linspace(-.31,.31,9)]
    msg=PointCloud2(ground+[(1.1,.21,-.1)]*250)
    sensor.accept(msg,1.)
    monkeypatch.setenv('V70_FLOOR_REVIEW','0')
    assert len(local_points(sensor,1.1))==0
    monkeypatch.setenv('V70_FLOOR_REVIEW','1')
    assert len(local_points(sensor,1.1))==250
    assert local_points(sensor,1.6) is None
