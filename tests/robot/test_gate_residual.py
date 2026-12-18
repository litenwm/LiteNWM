import importlib.util,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from fake_ros_runtime import install,Twist

def bridge_for_test(monkeypatch):
    install(monkeypatch)
    folder=Path(__file__).resolve().parents[2]/'deploy/v70_go2_orin'
    spec=importlib.util.spec_from_file_location('reviewed_bridge',folder/'safe_bridge_v5.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    node=m.SafeBridgeV5()
    node.dry_run=False
    node.stop_file=NS(exists=lambda:False)
    node.arm_file=NS(is_file=lambda:True)
    node.cloud_valid=node.ground_valid=True
    node.last_cmd_time=node.last_odom_time=node.last_cloud_time=node.last_status_log=time.monotonic()
    return node

@pytest.mark.parametrize('old_v,old_w,v,w,front,turn',[
    (.25,.15,.25,0.,True,False),(.25,-.15,.25,0.,True,False),
    (.25,.35,0.,.35,False,True),(.25,-.35,0.,-.35,False,True)])
def test_disallowed_residual(monkeypatch,old_v,old_w,v,w,front,turn):
    b=bridge_for_test(monkeypatch)
    b.forward_clear=front;b.rotation_clear=turn
    b.requested=Twist();b.requested.linear.x=v;b.requested.angular.z=w
    b.output.linear.x=old_v;b.output.angular.z=old_w
    b.control_timer()
    safe=b.publisher.messages[-1]
    assert (safe.linear.x,safe.angular.z)==(0.,0.)
    assert (b.output.linear.x,b.output.angular.z)==(0.,0.)
def test_enabled_slew_preserved(monkeypatch):
    b=bridge_for_test(monkeypatch)
    b.forward_clear=b.rotation_clear=True
    b.requested=Twist();b.requested.linear.x=.25
    b.output.linear.x=.25;b.output.angular.z=.15
    b.control_timer()
    safe=b.publisher.messages[-1]
    assert safe.linear.x>0 and 0.<safe.angular.z<.15
