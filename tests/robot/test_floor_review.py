import pytest,random
from safe_bridge_review import evaluate_ground_aware_clearance as review
from safe_bridge_core import evaluate_ground_aware_clearance as baseline
from v70_floor_support import lower_floor
KW=dict(min_forward_clearance_m=.65,corridor_half_width_m=.32,rotation_clearance_radius_m=.48,min_height_above_ground_m=.08,max_height_above_ground_m=.60,min_finite_points=50)
def surface(z):
    return [(.35+.08*i,-.32+.08*j,z) for i in range(13) for j in range(9)]
def test_dense_wall():
    f=surface(-.4)
    wall=[(.55,0.,-.15)]*180
    old=baseline(f+wall,**KW)
    new=review(f+wall,review_floor=True,**KW)
    assert old['forward_clear'] and not new['forward_clear']
    assert new['ground_height_m']==-.4
def test_lower_outliers():
    assert lower_floor(surface(-.15)+[(1,.1,-.4)]*500,-.15) is None
    assert lower_floor(surface(-.15)+[(1,.1,-.4)]*500+[(.9,.2,-.4)]*500,-.15) is None
@pytest.mark.parametrize('z',[-.5,-.36,-.29])
def test_height_variation(z):
    f=surface(z)
    assert lower_floor(f+[(.55,.12,z+.2)]*300,z+.2)==pytest.approx(z)
    assert lower_floor(f,z) is None
    for side in [-1,1]:
        block=[(.44,.09*side,z+.2)]*190
        r=review(f+block,review_floor=True,**KW)
        assert not r['forward_clear'] and not r['rotation_clear']
@pytest.mark.parametrize('n',[0,1,20,49])
def test_sparse_sensor(n):
    r=review(surface(-.42)[:n],review_floor=True,**KW)
    assert not r['forward_clear'] and not r['rotation_clear']
def test_no_veto_removed():
    rng=random.Random(1229)
    for _ in range(500):
        f=surface(rng.uniform(-.5,-.3))
        z=rng.uniform(-.23,.08)
        obstacle=[(rng.uniform(.30,1.2),rng.uniform(-.4,.4),z) for i in range(rng.randint(1,250))]
        pts=f+obstacle+[(rng.uniform(-.8,.8),rng.uniform(-.5,.5),rng.uniform(-.6,.3)) for i in range(10)]
        old=baseline(pts,**KW)
        assert old==review(iter(pts),review_floor=False,**KW)
        new=review(iter(pts),review_floor=True,**KW)
        for k in ['forward_clear','rotation_clear']:
            assert not new[k] or old[k]
