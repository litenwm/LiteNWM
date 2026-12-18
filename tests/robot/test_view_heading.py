import numpy as np, pytest
from types import SimpleNamespace as S
import v70_view_heading as vh
from PIL import Image

@pytest.mark.parametrize("sign",[-1,1])
def test_multiscale_vote(sign):
    x=np.zeros((2,2,2,3))
    x[:,:,:,1-sign]=1
    assert vh.classify(x)==sign
    assert vh.classify(x[:,:,:,::-1])==-sign
    x[0,:,0,1]=2
    assert vh.classify(x)==0
    x[0]=np.nan
    assert vh.classify(x)==0
    assert vh.classify(np.zeros_like(x))==0

def job(seq=0):
    return S(sequence=seq,goal_sha256='a',interlock_generation=3,route_index=1,
              motion_authorized_at_snapshot=True,visual_recheck_only=False,
              snapshot_pose=S(yaw=0.),snapshot_time=float(seq),image_sha256=[str(seq)])

cfg=S(continuous_forward_arc=True,drive_steering_deadband_rad=.07,
       continuous_forward_arc_max_yaw_rad=.27,turn_tolerance_rad=.05)

def observe(j,prev):
    states=[dict(abstained=False,archive_energy=0.,live_execution_gate_filter_enabled=True,
                reference_nomad_x16=None,dino=None,base_candidates=None)]*2
    return vh.observe(None,states,[],None,None,cfg,j,prev)

def control(j,prev,cue,yaw=0.,prefix=((.21,.05,.1),(.31,.02,.06))):
    return vh.steer(j,prev,cue,S(yaw=yaw),prefix,cfg,.27,.35)

@pytest.mark.parametrize('sign',[-1,1])
def test_heading_transition(monkeypatch,sign):
    monkeypatch.setattr(vh,'axis',lambda im:dict(confidence=.75,offset=0.))
    cue=observe(job(),None)
    state,a=control(job(),None,cue)
    assert len(a)==1 and a[0,2]==0 and a[0,0]<=.211
    monkeypatch.setattr(vh,'axis',lambda im:None)
    monkeypatch.setattr(vh,'locate',lambda *a:dict(side=sign))
    cue=observe(job(1),state)
    state,a=control(job(1),state,cue)
    assert a[0,2]==0.
    assert not observe(job(1),state)
    j=job(2)
    j.interlock_generation+=1
    assert not observe(j,state)
    j=job(2)
    j.image_sha256=['1']
    assert not observe(j,state)
    cue=observe(job(2),state)
    assert cue['mode']=='bend'
    state,a=control(job(2),state,cue)
    assert np.isclose(np.linalg.norm(a[0,:2]),np.hypot(.21,.05))
    assert np.isclose(a[0,2],sign*.27)
    monkeypatch.setattr(vh,'locate',lambda *a:dict(side=-sign))
    assert 'turn' not in observe(job(3),state)

@pytest.mark.parametrize("bad", [[],[[0,0,.1]],[[.1,0,np.nan]],[[.1,.2]]])
def test_bad_prefix(bad):
    c=dict(mode='turn',count=1,turn=.2,sign=1,anchor=0.)
    assert control(job(),None,c,prefix=bad)==(None,None)
    assert control(job(),None,c,yaw=.5)==(None,None)
    j=job()
    j.motion_authorized_at_snapshot=False
    assert control(j,None,c)==(None,None)
    assert not vh.observe(None,[{'abstained':True}]*2,[],None,None,cfg,j,None)

def test_one_peer_cannot_steer(monkeypatch):
    j=job(1)
    one=dict(abstained=False,archive_energy=.2,live_execution_gate_filter_enabled=True)
    miss=dict(abstained=True)
    prior=(('a',1,3),0,0.,'0','axis',0,0,0.)
    monkeypatch.setattr(vh,'axis',lambda im:dict(confidence=.7,offset=0.))
    def apply(a,b,prev):
        return vh.observe(None,[a,b],[],None,None,cfg,j,prev)
    assert not apply(one,miss,None)
    assert not apply(miss,miss,prior)
    assert not apply(dict(one,live_execution_gate_filter_enabled=False),miss,prior)
    for a,b in [(one,miss),(miss,one)]:
        cue=apply(a,b,prior)
        assert cue['mode']=='axis' and 'turn' not in cue
        assert control(j,prior,cue)[1][0,2]==0
    monkeypatch.setattr(vh,'axis',lambda im:None)
    assert not apply(one,miss,prior)
    monkeypatch.setattr(vh,'locate',lambda *a:dict(side=1))
    assert apply(one,miss,prior[:5]+(1,1,0.))['mode']=='axis'
    assert 'turn' not in apply(one,miss,prior[:5]+(-1,1,0.))
    j.interlock_generation+=1
    assert not apply(one,miss,prior)


@pytest.mark.parametrize("motion,settle,now,skipped", [
    (True,False,3.,True),(False,True,3.01,True),(True,False,2.99,False),
    (False,False,5.,False),(True,False,float('nan'),True)])
def test_optional_probe_deadline(monkeypatch,motion,settle,now,skipped):
    monkeypatch.setattr(vh,"time",S(monotonic=lambda:now))
    called=[]
    monkeypatch.setattr(vh,"locate",lambda *args:called.append(1) or {'side':1})
    j=job(1)
    j.motion_prefetch,j.settle_prefetch=motion,settle
    j.optional_probe_cutoff=3.
    result=vh._optional_location(None,None,None,j)
    assert bool(called)!=skipped and bool(result.get('budget_skip'))==skipped
    if skipped:
        assert 'mode' not in result and 'turn' not in result
