from types import SimpleNamespace as NS
import pytest,numpy as np
from v70_flank import Flank,blocked,postpone
from fake_ros_runtime import PointCloud2,install

ground=[(x,y,-.4) for x in np.linspace(.35,1.35,13) for y in np.linspace(-.31,.31,9)]
cfg=NS(continuous_forward_arc_max_vx=.24,drive_min_wz=.35)
@pytest.mark.parametrize('s',(-1,1))
def test_body_frame(s):
    assert blocked(np.array(ground),s,.69) is False
    assert blocked(np.array(ground+[(.5,s,-.15)]),s,.69) is True
    assert blocked(np.array(ground+[(.5,-s,-.15)]),s,.69) is False
    assert blocked(np.array(ground+[(-.6,s,-.15)]),s,.69) is False
    assert blocked(np.array(ground[:12]),s,.69) is None
    assert blocked(np.array(ground),0,.69) is None
    assert blocked(np.array(ground+[(.5,s,-.4)]),s,.69) is False

def test_sensor(monkeypatch):
    install(monkeypatch)
    q=dict(mode='bend',sign=1,anchor=.4,count=1,turn=.27)
    sensor=Flank()
    assert not postpone(q,sensor,cfg,1.)['mode']
    msg=PointCloud2(ground+[(.5,1.,-.15)])
    sensor.accept(msg,1.)
    result=postpone(q,sensor,cfg,1.05)
    assert result['mode']=='axis' and 'turn' not in result
    sensor.accept(msg,1.55)
    assert not postpone(q,sensor,cfg,1.56)['mode']
    sensor.accept(PointCloud2(ground),2.)
    assert postpone(q,sensor,cfg,2.1)['turn']==q['turn']
    assert q==postpone(q,None,cfg,2.1)
    sensor.accept(PointCloud2([]),3.)
    assert not postpone(q,sensor,cfg,3.1)['mode']
