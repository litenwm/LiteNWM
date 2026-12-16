"""Behavioral checks for no-reuse Go2 execution; no ROS or weights needed."""
from pathlib import Path
import ast
import sys
import math

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/v70_go2_orin"))
from fresh_plan_gate import FreshPlanGate


def test_accepted_action_cannot_execute_again_when_planner_abstains():
    gate = FreshPlanGate()
    action = [0.12, 0.01, 0.05]
    assert gate.consume(sequence=4, interlock=True, abstained=False, action=action).allowed
    assert not gate.consume(sequence=5, interlock=True, abstained=True, action=action).allowed
    assert not gate.consume(sequence=4, interlock=True, abstained=False, action=action).allowed
    assert gate.consume(sequence=6, interlock=True, abstained=False, action=action).allowed
    assert not gate.consume(sequence=5, interlock=True, abstained=False, action=action).allowed


def test_disarm_invalid_and_zero_actions_cannot_consume_or_start_motion():
    gate = FreshPlanGate()
    assert not gate.consume(sequence=0, interlock=False, abstained=False, action=[.1, 0, 0]).allowed
    assert not gate.consume(sequence=0, interlock=True, abstained=False, action=[math.nan, 0, 0]).allowed
    assert not gate.consume(sequence=0, interlock=True, abstained=False, action=[0, 0, 0]).allowed
    assert gate.last_consumed_sequence == -1
    assert gate.consume(sequence=0, interlock=True, abstained=False, action=[.1, 0, 0]).allowed


REUSE_HELPERS = {"_start_last_valid_action_replay", "_start_inflight_forward_bridge",
                 "_start_abstention_forward_reposition",
                 "_start_target_loss_forward_continuation"}
POLICY_GUARD = "not self.action_reuse_enabled"


def _guarded_by_policy(function, window=4):
    return any(isinstance(stmt, ast.If) and ast.unparse(stmt.test) == POLICY_GUARD
               and isinstance(stmt.body[-1], ast.Return) for stmt in function.body[:window])


def test_every_motion_start_is_fresh_gated_or_policy_guarded():
    # Integration contract: the one fresh start is behind the consumed-plan
    # gate; every other start belongs to the realrobot policy and returns
    # before moving when --execution-policy fresh_h1 is selected.
    text = (ROOT / "deploy/v70_go2_orin/v70_live_nav_fast.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    methods = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    starts = {}
    for name, function in methods.items():
        for node in ast.walk(function):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "start"
                    and ast.unparse(node.func.value) == "self.follower"):
                starts.setdefault(name, []).append(ast.unparse(node.args[0]))
    assert set(starts) <= REUSE_HELPERS | {
        "_handle_target_visual_recheck", "_handle_plan_output", "_control_timer"}
    for name in REUSE_HELPERS:
        assert _guarded_by_policy(methods[name]), name
    assert _guarded_by_policy(methods["_handle_target_visual_recheck"])
    assert starts["_handle_plan_output"] == ["execution_action"]
    handler = ast.get_source_segment(text, methods["_handle_plan_output"])
    assert handler.index("self.fresh_plan_gate.consume(") < handler.index(
        "self.follower.start(execution_action")
    # fresh_h1 reproduces the public raw-H1 prefix, so no H2 is ever queued.
    assert "# fresh_h1: one freshly selected raw H1 per planning sequence." in handler
    # The control loop only continues the queued H2 of the current fresh plan.
    assert starts["_control_timer"] == ["next_action", "next_action"]
    timer = ast.get_source_segment(text, methods["_control_timer"])
    assert timer.count("next_action = self.pending_execution_actions.pop(0)") == 2


def test_policy_and_support_recovery_arguments_are_validated():
    text = (ROOT / "deploy/v70_go2_orin/v70_live_nav_fast.py").read_text(encoding="utf-8")
    assert 'choices=("realrobot", "fresh_h1")' in text
    assert "support_recovery_enabled = not bool(args.disable_support_recovery)" in text
    assert "V70_ENABLE_SUPPORT_RECOVERY_SHADOW" not in text
    offline = (ROOT / "robot/offline_plan.py").read_text(encoding="utf-8")
    assert "enable_support_recovery=not args.no_support_recovery" in offline


def test_offline_smoke_uses_real_follower_and_never_imports_ros():
    import runpy
    module = runpy.run_path(str(ROOT / "robot/smoke_test.py"))
    assert module["main"]() == 0
    assert "rclpy" not in sys.modules
    assert "unitree_sdk2py" not in sys.modules


def test_abstention_report_is_standard_json():
    from robot.offline_plan import json_safe
    import json
    value = json_safe({"abstained": True, "archive_energy": math.inf,
                       "actions": [[0.0, 0.0, 0.0]]})
    encoded = json.dumps(value, allow_nan=False)
    assert json.loads(encoded)["archive_energy"] is None
