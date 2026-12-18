import numpy as np,pytest,os
from types import SimpleNamespace
from PIL import Image
import v70_mirror_consensus as mirror
import v70_startup_alignment
import v70_turn_strength
def plan(a,energy,**extra):
    x=dict(selected_actions_h4=np.c_[np.full(4,.25),np.zeros(4),a],
           live_execution_gate_filter_enabled=True,abstained=False,archive_energy=energy)
    return dict(x,**extra)
@pytest.mark.parametrize('sign',[-1,1])
@pytest.mark.parametrize('context',['enabled','off','disabled','rejected','wrong','weak','notfirst','no_gate','same','reversal','hint'])
def test_select(monkeypatch,sign,context):
    monkeypatch.setenv('V70_DINO_PAIR','0' if context=='off' else '1')
    a=sign*np.ones(4)*.1
    direct=plan(a,.1,live_execution_gate_filter_enabled=context!='no_gate')
    other=plan(a if context!='same' else -a,.2,abstained=context=='rejected')
    if context=='reversal':other['selected_actions_h4'][0,2]*=-1
    pair=iter([direct,other])
    called=[]
    def observe(*args):
        called.append(True)
        return None
    monkeypatch.setattr(v70_turn_strength,'refine',lambda *a:(None,{}))
    monkeypatch.setattr(v70_startup_alignment,'startup_bearing',lambda *a,**kw:dict(valid=context!='weak',bearing_rad=sign*(.35 if context=='wrong' else -.35)))
    planner=SimpleNamespace(plan=lambda **kw:next(pair),startup_similarities=observe)
    img=Image.new('RGB',(32,32))
    data=mirror.plan_mirror_consensus(planner,observations=[img]*4,goal_image=img,poses=[],mode='consensus',startup_motion=context!='notfirst',turn_config=None if context=='disabled' else object(),route_intent_direction=1 if context=='hint' else 0)
    flip=context=='enabled'
    assert not data['abstained']
    np.testing.assert_allclose(data['selected_actions_h4'][:,2],-a if flip else a)
    assert data['mirror_consensus']['source']==('mirrored' if flip else 'direct')
    assert bool(called)==(context in ('enabled','wrong','weak'))
def test_bad_shape():
    assert mirror.unanimous_side({})==0
    assert mirror.unanimous_side({'selected_actions_h4':np.full((4,3),np.nan)})==0
