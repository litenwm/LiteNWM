"""Compare every field with the reference implementation on ROS-like clouds."""
import math
import numpy as np
import pytest
from safe_bridge_review import evaluate_ground_aware_clearance as evaluate

OPTIONS = dict(min_forward_clearance_m=.65, corridor_half_width_m=.32,
               rotation_clearance_radius_m=.48, min_height_above_ground_m=.08,
               max_height_above_ground_m=.60, min_finite_points=50)


def compare(rows, dtype, **opts):
    data = np.zeros(len(rows), dtype=[('intensity','u2'), ('y',dtype), ('x',dtype), ('z',dtype)])
    for col, name in enumerate('xyz'):
        data[name] = rows[:,col]
    reference = list(zip(data['x'],data['y'],data['z']))
    kw = {**OPTIONS, **opts}
    control = evaluate(reference, **kw)
    expected = evaluate(reference, review_floor=True, **kw)
    actual = evaluate(data.reshape(1,-1), review_floor=True, **kw)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value,float) and math.isnan(value):
            assert math.isnan(actual[key])
        else:
            assert value == actual[key], (key, value, actual[key])
    for key in ['forward_clear','rotation_clear']:
        assert not actual[key] or control[key]


@pytest.mark.parametrize('dtype', ['<f4','>f4','<f8'])
def test_cloud_parity(dtype):
    rng = np.random.default_rng(5412)
    for i in range(240):
        count = int(rng.integers(0, 350))
        ground = rng.uniform([.31,-.44,-.41],[1.19,.44,-.39],(count,3))
        wall = rng.uniform([.43,-.44,-.16],[1.19,.44,-.14],(int(rng.integers(0,480)),3))
        clutter = rng.uniform([-.55,-.6,-.5],[.75,.6,.3],(i%43,3))
        compare(np.vstack((ground, wall, clutter, [[np.nan,0,0],[np.inf,1,.1]])),dtype,
                min_ground_points=15+i%31, corridor_half_width_m=.27+i%10*.01)
    for n in [0,1,29,30,49,50]:
        compare(np.tile([1.,0.,-.4],(n,1)),dtype)
    ground = np.tile([1.,0.,-.4],(64,1))
    for distance in [.48,.65,.38,.42]:
        for x in [np.nextafter(distance,0),distance,np.nextafter(distance,1)]:
            for h in [.08,.105,.106,.24,.6]:
                for n in [1,3,4]:
                    compare(np.vstack([ground, np.tile([x,0.,h-.4],(n,1))]),dtype)


def test_bad_field_rejected():
    with pytest.raises((ValueError, KeyError)):
        evaluate(np.zeros(100,dtype=[('x','f4'),('y','f4')]),review_floor=True,**OPTIONS)
