"""Offline checks for the optional endpoint wait in the live control node."""
import importlib
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture
def nav(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'deploy/v70_go2_orin'))
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from fake_ros_runtime import install
    install(monkeypatch)
    key = 'v70_live_nav_fast'
    prev = sys.modules.pop(key, None)
    try:
        yield importlib.import_module(key)
    finally:
        sys.modules.pop(key, None)
        if prev is not None:
            sys.modules[key] = prev

@pytest.mark.parametrize('mode', ['motion', 'settle', 'ordinary'])
def test_endpoint_wait_scope(nav, mode):
    n = nav.V70LiveNavNode.__new__(nav.V70LiveNavNode)
    n.args = SimpleNamespace(operator_stop_only=True, execution_policy='realrobot')
    n.plan_inflight = True
    n.inflight_plan_motion_prefetch = mode == 'motion'
    n.inflight_plan_settle_prefetch = mode == 'settle'
    n.pending_execution_actions = []
    assert not n._wait_at_prefetch_endpoint()
    n.args.wait_for_prefetch = True
    assert n._wait_at_prefetch_endpoint() == (mode != 'ordinary')
    n.pending_execution_actions = [object()]
    assert not n._wait_at_prefetch_endpoint()
    n.pending_execution_actions.clear()
    n.plan_inflight = False
    assert not n._wait_at_prefetch_endpoint()
    n.plan_inflight = True
    n.args.execution_policy = 'fresh_h1'
    assert not n._wait_at_prefetch_endpoint()
    n.args.execution_policy = 'realrobot'
    n.args.operator_stop_only = False
    assert not n._wait_at_prefetch_endpoint()

@pytest.mark.parametrize('enabled', [False, True])
def test_prefetch_wait_cli(nav, monkeypatch, enabled, tmp_path):
    (tmp_path/'STOP').touch()
    argv = ['nav', '--route-manifest', str(ROOT/'robot/goal.example.json'),
            '--live', '--operator-stop-only', '--rolling-plan-prefetch',
            '--stop-file', str(tmp_path/'STOP'), '--arm-file', str(tmp_path/'ARM'),
            '--ready-file', str(tmp_path/'READY')]
    monkeypatch.setattr(sys, 'argv', argv + (['--wait-for-prefetch'] if enabled else []))
    args = nav.parse_args()
    nav.validate_args(args)
    assert args.wait_for_prefetch is enabled
    assert args.rolling_plan_prefetch


@pytest.mark.parametrize('flags,ok',[
    (['--ltwm-arc-probe'], True), (['--ltwm-turn-strength'], True),
    (['--ltwm-arc-probe','--ltwm-turn-strength'], False),
    (['--ltwm-arc-probe','--execution-policy','fresh_h1'], False),
    (['--ltwm-turn-strength','--ltwm-direction'], False),
    (['--ltwm-arc-probe','--long-route'], False),
])
def test_turn_options(nav,monkeypatch,tmp_path,flags,ok):
    (tmp_path/'STOP').touch()
    argv = ['nav','--live','--operator-stop-only','--route-manifest',str(ROOT/'robot/goal.example.json'),
            '--stop-file',str(tmp_path/'STOP'),'--arm-file',str(tmp_path/'ARM'),
            '--ready-file',str(tmp_path/'READY')]
    monkeypatch.setattr(sys,'argv',argv+flags)
    if ok:
        nav.validate_args(nav.parse_args())
    else:
        with pytest.raises(ValueError):
            nav.validate_args(nav.parse_args())


@pytest.mark.parametrize("generation,index,enabled,expected", [
    (3, 0, True, True), (3, 0, False, False),
    (4, 0, True, False), (3, 1, True, False),
])
def test_fresh_bend_scoped_to_active_route(nav, generation, index, enabled, expected):
    node = nav.V70LiveNavNode.__new__(nav.V70LiveNavNode)
    node.args = SimpleNamespace(curve_fresh_check=enabled)
    node.previous_bend = None
    assert not node._curve_needs_fresh_check()
    node.interlock_generation = generation
    node.route = SimpleNamespace(index=index)
    node.previous_bend = SimpleNamespace(key=(0, "goal", 3))
    assert node._curve_needs_fresh_check() is expected


@pytest.mark.parametrize("omitted", [
    None, "--curve-progress-guard", "--rolling-plan-prefetch", "--curve-tracking",
])
def test_curve_check_cli(nav, monkeypatch, tmp_path, omitted):
    (tmp_path / "STOP").touch()
    argv = ["nav", "--route-manifest", str(ROOT / "robot/goal.example.json"),
            "--live", "--operator-stop-only", "--rolling-plan-prefetch",
            "--curve-fresh-check", "--curve-tracking", "--curve-progress-guard",
            "--stop-file", str(tmp_path / "STOP"), "--arm-file", str(tmp_path / "ARM"),
            "--ready-file", str(tmp_path / "READY")]
    monkeypatch.setattr(sys, "argv", [x for x in argv if x != omitted])
    args = nav.parse_args()
    if omitted:
        with pytest.raises(ValueError, match="curve-fresh-check"):
            nav.validate_args(args)
    else:
        nav.validate_args(args)
        assert args.curve_fresh_check


def test_common_arc_requires_endpoint_check(nav, monkeypatch, tmp_path):
    (tmp_path / "STOP").touch()
    argv = ["nav", "--route-manifest", str(ROOT / "robot/goal.example.json"),
            "--live", "--operator-stop-only", "--rolling-plan-prefetch",
            "--curve-common-arc", "--curve-tracking", "--curve-progress-guard",
            "--stop-file", str(tmp_path / "STOP"), "--arm-file", str(tmp_path / "ARM"),
            "--ready-file", str(tmp_path / "READY")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="curve-common-arc"):
        nav.validate_args(nav.parse_args())
    monkeypatch.setattr(sys, "argv", argv + ["--curve-fresh-check"])
    nav.validate_args(nav.parse_args())


@pytest.mark.parametrize("omitted", ["--wait-for-prefetch", "--rolling-plan-prefetch",
                                       "--long-route", "--segment-prefetch", None])
def test_bounded_segment_cli(nav, omitted, tmp_path, monkeypatch):
    stop=tmp_path/'STOP'
    stop.touch()
    argv=['nav','--route-manifest',str(tmp_path/'route.json'),'--live',
          '--execution-policy','realrobot','--operator-stop-only','--long-route',
          '--rolling-plan-prefetch','--wait-for-prefetch','--segment-prefetch',
          '--stop-file',str(stop),'--ready-file',str(tmp_path/'READY'),'--arm-file',str(tmp_path/'ARM')]
    monkeypatch.setattr(sys,'argv',[i for i in argv if i!=omitted])
    if omitted:
        with pytest.raises(ValueError):
            nav.validate_args(nav.parse_args())
    else:
        nav.validate_args(nav.parse_args())
        monkeypatch.setattr(sys,'argv',argv+['--settle-plan-prefetch'])
        with pytest.raises(ValueError):
            nav.validate_args(nav.parse_args())


def test_anchor_preview_is_transactional(nav):
    g=nav.TaughtPathGuide.__new__(nav.TaughtPathGuide)
    g.portable=True
    g.paths=['a','b','c','d']
    g.frame_numbers=(0,2,4,6)
    g._navigation_start_pose=(0.,0.,0.)
    g.progress_anchor=0
    g.pending_anchor=None
    g._odometry_progress_frame=0
    g._odometry_progress_arc_m=0.
    g.straight_corridors=()
    g._completed_straight_corridors=set()
    g._teach_pose_rows=tuple((i,i*.5,0.,0.,i*.5) for i in range(7))
    g._teach_pose_by_frame={row[0]:row for row in g._teach_pose_rows}
    now=nav.Pose2D(0.,.3,0.,0.)
    audit=dict(enabled=True,route_intent_trusted=True,odometry_progress={'trusted':True},
               planning_goal_anchor=1,progress_anchor=0,route_intent_direction=0)
    assert g.same_segment(1,now,audit)
    for bad in [dict(startup_relocalized=True),dict(pending_anchor=1),dict(progress_anchor=1),
                dict(route_intent_direction=1),dict(segment_entry=True),
                dict(terminal_anchor_active=True),dict(planning_goal_anchor=2),
                dict(odometry_progress={'trusted':False}),dict(route_intent_trusted=False)]:
        assert not g.same_segment(1,now,dict(audit,**bad))
    assert not g.same_segment(1,nav.Pose2D(1.,1.,0.,0.),audit)
    assert not g.same_segment(1,nav.Pose2D(1.,0.,5.,0.),audit)
    assert not g.same_segment(3,now)
    clone=g.preview()
    clone._completed_straight_corridors.add((0,1))
    clone.pending_anchor=2
    assert (g.progress_anchor,g._odometry_progress_frame,g.pending_anchor)==(0,0,None)
    assert not g._completed_straight_corridors


def test_drive_window(nav):
    n=nav.V70LiveNavNode.__new__(nav.V70LiveNavNode)
    n.args=SimpleNamespace(segment_prefetch=True)
    n.long_guide=SimpleNamespace(same_segment=lambda anchor,pose:anchor==1 and pose.x<1.)
    n.active_anchor=1
    n.plan_inflight=False
    n.pending_execution_actions=[]
    n.follower=SimpleNamespace(phase=nav.FollowerPhase.DRIVE,_target_distance_m=.25,
                                config=SimpleNamespace(drive_tolerance_m=.025))
    def ready(x,progress):
        return n._segment_window_open(SimpleNamespace(progress_m=progress),
                                      nav.Pose2D(0.,x,0.,0.))
    assert ready(.4,.18)
    assert not ready(.4,.03) and not ready(.4,.23)
    assert not ready(.95,.18)
    n.pending_execution_actions=[object()]
    assert not ready(.4,.18)
    n.pending_execution_actions=[]
    n.follower.phase=nav.FollowerPhase.TURN
    assert not ready(.4,.18)


@pytest.mark.parametrize('reason', ['prefetch_visual_budget','rolling_prefetch_age_limit',
                                    'anchor','abstention','generation'])
def test_incomplete_results_do_not_start_a_stride(nav,reason):
    n=nav.V70LiveNavNode.__new__(nav.V70LiveNavNode)
    n.curve_progress=n.previous_bend=n.startup_target=None
    n.invalidated_plan_sequences=set()
    n.route=SimpleNamespace(index=0)
    n.args=SimpleNamespace(operator_stop_only=True,planner_timeout=20.,
                           stationary_translation_tolerance=.05,stationary_yaw_tolerance=.1,
                           segment_prefetch=True)
    n.external_control_rebase_pending=False
    n.pending_execution_actions=[]
    n.follower=SimpleNamespace(active=False)
    pose=nav.Pose2D(1.,0.,0.,0.)
    n.odom=SimpleNamespace(latest=lambda:pose)
    n.interlock_generation=4
    n.active_anchor=2
    n.long_guide=SimpleNamespace(same_segment=lambda *a:True)
    job=SimpleNamespace(sequence=4,route_index=0,snapshot_time=1.,snapshot_pose=pose,
                        motion_prefetch=True,settle_prefetch=False,
                        segment_snapshot=1 if reason=='anchor' else 2,
                        interlock_generation=3 if reason=='generation' else 4)
    data=dict(abstained=reason=='abstention')
    if reason=='prefetch_visual_budget':
        data.update(mirror_consensus={'heading':{'budget_skip':'dino_crops'}})
        n.long_guide=None
    events=[]
    n._log=lambda name,**kw:events.append(kw.get('reason',name))
    n._publish_zero=lambda:events.append('zero')
    n._handle_plan_output(nav.PlanningOutput(job,data,4.),6. if reason=='rolling_prefetch_age_limit' else 4.)
    assert not n.follower.active and n.active_anchor==2 and not n.plan_inflight
    assert events[-1]==(reason if 'prefetch_' in reason else 'segment_prefetch_requires_stationary_plan')


def test_drive_refusal_needs_fresh_observation(nav, monkeypatch):
    monkeypatch.setenv("V70_SHORT_BLOCK_RETRY", "1")
    n = nav.V70LiveNavNode.__new__(nav.V70LiveNavNode)
    n.args = SimpleNamespace(live=True, operator_stop_only=True, long_route=False,
                             execution_policy="realrobot")
    n.long_guide = None
    n.follower = SimpleNamespace(config=SimpleNamespace(safety_block_timeout_s=1.2))
    n._log = lambda *a, **kw: None
    c = SimpleNamespace(complete=True, fault=False, replan_required=True,
                        reason="drive_safety_handshake_replan")
    for i, delay in enumerate([0., 1.2, 2.4, 3.6, 4.5, 4.5]):
        n.last_non_abstained_action = object()
        n.rolling_prefetch_after = 2.
        assert n._short_drive_blocked(c, 10. * i)
        assert n._blocked_until == pytest.approx(10. * i + delay)
        assert n.rolling_prefetch_after is None
        assert n.last_non_abstained_action is None
    c.reason = "action_complete"
    c.replan_required = False
    assert not n._short_drive_blocked(c, 65.)
    assert n._blocked_drives == 0
    c.reason = "drive_safety_handshake_replan"
    c.replan_required = True
    n.args.long_route = True
    assert not n._short_drive_blocked(c, 66.)
    n.args.long_route = False
    monkeypatch.setenv("V70_SHORT_BLOCK_RETRY", "0")
    assert not n._short_drive_blocked(c, 67.)
