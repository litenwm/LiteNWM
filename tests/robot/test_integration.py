from types import SimpleNamespace
from PIL import Image
import numpy as np,pytest
import v70_mirror_consensus as mirror
import v70_startup_alignment,v70_startup_motion,v70_amplitude
def result(sign,energy):
 return dict(selected_actions_h4=np.array([[.2,.01*sign,.065*sign]]*4),live_execution_gate_filter_enabled=True,abstained=False,archive_energy=energy)
@pytest.mark.parametrize('flipped',[True,False])
@pytest.mark.parametrize('direction',[1,-1])
@pytest.mark.parametrize('context',['switch','disabled','explicit','guided','weak_motion','center','not_first','no_dino','no_gate','rejected','recovery','fallback','conflict','same_side','dead'])
def test_peer(monkeypatch,flipped,direction,context):
 assert hasattr(mirror,'prefer_peer')
 monkeypatch.setenv('V70_LTWM_PEER','0' if context=='disabled' else '1')
 monkeypatch.setenv('V70_DINO_PAIR','0' if context=='no_dino' else '1')
 a=result(direction,.2 if flipped else .1)
 b=result(direction,.1 if flipped else .2)
 native,peer=(b,a) if flipped else (a,b)
 if context=='no_gate':peer['live_execution_gate_filter_enabled']=False
 if context=='rejected':peer['abstained']=True
 if context=='recovery':peer['directional_recovery']={'selected':True}
 if context=='same_side':peer['selected_actions_h4'][:,2]*=-1
 if context=='dead':peer['selected_actions_h4'][0,2]=0.
 cue={'center':'small_offset','conflict':'mirror_disagreement'}.get(context,'weak_matches')
 monkeypatch.setattr(v70_startup_alignment,'startup_bearing',lambda *a,**kw:dict(valid=False,reason=cue))
 monkeypatch.setattr(v70_amplitude,'compare',lambda *a,**kw:(None,{}))
 c=np.ones((2,17,2,4));c[:,10:]-=direction*.1
 if context=='weak_motion':c[0,:,:,:]=1
 m=dict(physical_costs=c.tolist(),vote=0,side=direction,reason='no_physical_advantage',supported=list(range(1,17)))
 monkeypatch.setattr(v70_startup_motion,'refine_start',lambda *a,**kw:(None,m))
 plans=iter([a,b]);planner=SimpleNamespace(plan=lambda **kw:next(plans),startup_similarities=lambda *a:None)
 im=Image.new('RGB',(32,32))
 out=mirror.plan_mirror_consensus(planner,observations=[im]*4,goal_image=im,poses=[],mode='fallback' if context=='fallback' else 'consensus',startup_motion=context!='not_first',turn_config=object(),amplitude=True,phases=True,early_search=True,execution_probe=(1.,1.),route_intent_direction=1 if context=='explicit' else 0,neutral_taught_route=context=='guided')
 audit=out['mirror_consensus']
 assert ('ltwm_peer' in audit)==(context=='switch')
 if context=='switch':
  assert audit['source']==('direct' if flipped else 'mirrored')
  np.testing.assert_allclose(out['selected_actions_h4'],peer['selected_actions_h4']*([1,1,1] if flipped else [1,-1,-1]))
  assert audit['ltwm_peer']['previous']==('mirrored' if flipped else 'direct')
