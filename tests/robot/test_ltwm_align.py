from types import SimpleNamespace as NS
from PIL import Image
import numpy as np
import pytest
from v70_ltwm_align import vote, bank, axis, session, steer, observe

cfg=NS(continuous_forward_arc=True,drive_steering_deadband_rad=.07,
       continuous_forward_arc_max_yaw_rad=.27)
prefix=[[.22,.01,.01],[.20,.02,.09]]
def job(seq=0):
    return NS(sequence=seq,goal_sha256='a',interlock_generation=3,route_index=1,
              motion_authorized_at_snapshot=True,visual_recheck_only=False,
              snapshot_pose=NS(yaw=0.),snapshot_time=float(seq),image_sha256=[str(seq)])

def act(seq=0,prev=None,sign=1,drift=0,**kw):
    j=job(seq)
    for k,v in kw.items():setattr(j,k,v)
    return steer(j,prev,dict(turn=sign*.17),NS(yaw=drift),prefix,cfg,.27,.35)

@pytest.mark.parametrize('sign',[-1,1])
def test_motion_rebase_and_window(sign):
    state=None
    for seq in range(4):
        state,a=act(seq,state,sign,sign*.22)
        assert a.shape==(1,3)
        assert a[0,2]==pytest.approx(sign*.12)
        assert np.linalg.norm(a[0,:2])==pytest.approx(np.linalg.norm(prefix[0][:2]))
    assert act(4,state,sign)==(None,None)

@pytest.mark.parametrize('kw',[dict(interlock_generation=4),dict(goal_sha256='b'),
    dict(visual_recheck_only=True),dict(motion_authorized_at_snapshot=False),
    dict(route_index=2),dict(snapshot_time=0),dict(image_sha256=['0']),
    dict(drift=.36),dict(drift=.31),dict(sign=-1),dict(drift=float('nan'))])
def test_invalidate(kw):
    assert act(1,act()[0],**kw)==(None,None)

@pytest.mark.parametrize('bad', [[],[[0,0,.1]],[[.1,0,np.nan]],[[.1,.2]]])
def test_cannot_rescue(bad):
    assert steer(job(),None,dict(turn=.25),NS(yaw=0.),bad,cfg,.27)==(None,None)

def test_blank_view():
    assert axis(Image.new('RGB',(320,240))) is None
    assert observe(None,[dict(abstained=True)]*2,[],None,cfg)=={}

def test_bank():
    w=bank([dict(reference_nomad_x16=np.ones((1,16,4,2)).cumsum(2))]*2,cfg)
    assert w.shape==(16,4,2)
    np.testing.assert_allclose(w[1:8],w[8:15]*[1,-1],atol=1.e-6)

def pool(sign):
    a=np.zeros((1,17,4,3));a[0,2:9,:,2]=.17;a[0,9:16,:,2]=-.17
    z=np.ones((1,17,8));z[0,2:9,:]-=.1*sign
    return dict(valid=np.ones((1,17),bool),majority_support=np.ones((1,17),bool),
                actions_h4=a,raw_ltwm_features=z)
@pytest.mark.parametrize('sign',[-1,1])
def test_symmetric(sign):
    a,b=pool(sign),pool(sign)
    assert vote([a,b])['turn']==pytest.approx(sign*.17)
    assert vote([a,pool(-sign)])=={}
    b['majority_support'][0,3:9]=False
    assert vote([a,b])=={}
    assert vote([pool(0),pool(0)])=={}

from v70_ltwm_align import revise

def fixed(s):
    q=pool(s)
    return dict(fixed=q)
@pytest.mark.parametrize('s',[-1,1])
def test_rolling_no_inference(s):
    states=[fixed(s),fixed(-s)]
    q=revise(states,s*.17)
    assert q['turn']==pytest.approx(s*.17)
    assert q['fixed_votes']==[s,s] and not q.get('batches')
    assert 'turn' not in revise(states,-s*.17)
    assert 'turn' not in revise([fixed(s),fixed(s)],s*.17)
    assert 'turn' not in revise([fixed(0),fixed(-s)],s*.17)
    states[0]['fixed']['majority_support'][:]=False
    assert 'turn' not in revise(states,s*.17)
    assert not revise([{},{}],s*.17)
    assert not revise(states,float('nan'))
