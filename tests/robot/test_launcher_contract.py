"""Run the real Bash launcher with inert processes and inspect actual argv."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import ast
import argparse
import math

import pytest

ROOT=Path(__file__).resolve().parents[2]


def bash_path():
    if os.name=='nt':
        git=shutil.which('git')
        if git:
            path=Path(git).parent.parent/'bin/bash.exe'
            if path.is_file():return str(path)
    path=shutil.which('bash')
    if not path:pytest.skip('Bash is required for launcher integration')
    return path


def script(path,text):
    path.write_bytes(text.encode());path.chmod(0o755);return str(path).replace('\\','/')


@pytest.mark.parametrize('ltwm_compare', [False, True])
@pytest.mark.parametrize('mode,manual,policy,long_route', [
    (mode, manual, policy, False)
    for mode, manual in [('shadow', False), ('live', False), ('live', True)]
    for policy in ['realrobot', 'fresh_h1']
] + [('shadow', False, 'realrobot', True), ('live', True, 'realrobot', True)])
def test_real_launcher_argv_is_valid_and_no_implicit_arm(tmp_path,mode,manual,policy,long_route,ltwm_compare):
    tools=tmp_path/'tools';tools.mkdir();log=tmp_path/'argv.log'
    fake_python=script(tools/'python.sh','''#!/usr/bin/env bash
printf '%s\\037' "$@" > "$FAKE_ARGV_LOG.$$"
printf '\\n' >> "$FAKE_ARGV_LOG.$$"
exit 0
''')
    script(tools/'setsid','#!/usr/bin/env bash\nexec "$@"\n')
    script(tools/'pgrep','#!/usr/bin/env bash\nexit 1\n')
    # Exercise the exact unset-variable pattern in ROS setup under set -u.
    ros=script(tmp_path/'ros.bash','export MOCK_ROS_OPTIONAL="$MOCK_UNSET_TRACE_VAR"\n')
    stop=tmp_path/'STOP';arm=tmp_path/'ARM';stop.touch()
    goal=tmp_path/'goal.json';goal.write_text('{}')  # preflight is inert here
    env=os.environ.copy();env.update({
        'PATH':str(tools)+os.pathsep+env['PATH'],
        'V70_PYTHON':fake_python,'V70_ROS_SETUP':ros,'V70_SENSOR_SETUP':'',
        'V70_OUTPUT_DIR':str(tmp_path/'run'),'GO2_NAV_STOP_FILE':str(stop),
        'GO2_MOTION_ARM_FILE':str(arm),'V70_OPERATOR_POSTURE':'standing',
        'V70_OPERATOR_STOP_ONLY':'1' if manual else '0',
        'V70_OPERATOR_STOP_ACK':'I_WILL_STOP_THE_ROBOT_MANUALLY' if manual else '',
        'V70_INTERFACE':'fake0','V70_ODOM_TOPIC':'/test/odom','V70_CLOUD_TOPIC':'/test/cloud',
        'FAKE_ARGV_LOG':str(log),'MSYS2_ARG_CONV_EXCL':'*',
        'V70_EXECUTION_POLICY':policy,
        'V70_WAIT_FOR_PREFETCH':'1' if manual and policy=='realrobot' and not long_route else '0',
        'V70_CURVE_TIMING':'1', 'V70_CURVE_FRESH_CHECK':'1', 'V70_CURVE_COMMON_ARC':'1',
        'V70_CURVE_TRACKING':'1', 'V70_CURVE_PROGRESS_GUARD':'1', 'V70_CURVE_REQUIRE_PROGRESS':'1',
        'V70_CENTERED_FALLBACK':'1' if manual and policy=='realrobot' and not long_route else '0',
        'V70_MODEL_BEARING':'1' if manual and policy=='realrobot' and not long_route else '0',
        'V70_TURN_LOOKAHEAD':'1' if manual and policy=='realrobot' and not long_route else '0',
        'V70_STARTUP_ALIGNMENT':'1' if manual and policy=='realrobot' else '0',
    })
    for name in ('V70_CEM_ITERATIONS','V70_ROLLING_PLAN_PREFETCH','V70_PLANNED_NEUTRAL_MOVE',
                 'V70_AGGRESSIVE_NAV','V70_SUPPORT_RECOVERY','V70_ACTIVE_HISTORY_SCAN'):
        env.pop(name,None)
    for key in ('V70_LONG_ROUTE', 'V70_MIRROR_CONSENSUS', 'V70_SETTLE_PLAN_PREFETCH'):
        env.pop(key,None)
    env['V70_LTWM_DIRECTION']='1' if ltwm_compare else '0'
    if ltwm_compare and not long_route:
        env['V70_MIRROR_CONSENSUS']='consensus'
    if long_route:
        env.pop('V70_STARTUP_ALIGNMENT')
        env.pop('V70_OPERATOR_STOP_ONLY')
    launcher='run_long_route.bash' if long_route else 'run_go2.bash'
    result=subprocess.run([bash_path(),str(ROOT/'robot'/launcher),mode,str(goal)],
                          cwd=ROOT,env=env,text=True,capture_output=True,timeout=15)
    assert result.returncode==0,(result.stdout,result.stderr)
    calls=[line.rstrip('\x1f').split('\x1f') for file in tmp_path.glob('argv.log.*')
           for line in file.read_text().splitlines()]
    planner=next(c for c in calls if c[0].endswith('v70_live_nav_fast.py'))
    assert planner[planner.index('--interface')+1]=='fake0'
    assert planner[planner.index('--odom-topic')+1]=='/test/odom'
    assert ('--live' in planner)==(mode=='live')
    assert planner[planner.index('--execution-policy')+1]==policy
    assert ('--long-route' in planner)==long_route
    assert ('--centered-fallback' in planner)==(manual and policy=='realrobot' and not long_route)
    assert ('--model-bearing' in planner)==(manual and policy=='realrobot' and not long_route)
    for option in ('--curve-tracking', '--curve-progress-guard', '--curve-require-progress',
                   '--curve-fresh-check', '--curve-common-arc'):
        assert (option in planner)==(manual and policy=='realrobot' and not long_route)
    assert ('--turn-lookahead' in planner)==(manual and policy=='realrobot' and not long_route)
    assert ('--startup-alignment' in planner)==(long_route or (manual and policy=='realrobot'))
    assert '--disable-support-recovery' not in planner
    assert planner[planner.index('--mirror-consensus')+1]==('consensus' if long_route or ltwm_compare else 'fallback' if policy=='realrobot' else 'off')
    assert ('--curve-timing' in planner)==(ltwm_compare and manual and policy=='realrobot' and not long_route)
    assert ('--ltwm-direction' in planner)==(ltwm_compare and manual and policy=='realrobot' and not long_route)
    realrobot=policy=='realrobot'
    if mode=='live':
        assert '--async-plan-images' in planner and '--save-plan-images' in planner
        assert ('--operator-stop-only' in planner)==manual
        assert planner[planner.index('--cem-iterations')+1]==('3' if realrobot else '1')
        assert ('--wait-for-prefetch' in planner)==(realrobot and manual and not long_route)
        assert ('--rolling-plan-prefetch' in planner)==(realrobot and manual and not long_route)
        assert ('--aggressive-navigation' in planner)==realrobot
        # realrobot scans only in automatic-arrival live runs.
        assert ('--active-history-scan' in planner)==(realrobot and not manual)
    else:assert '--shadow-once' in planner
    executor=next(c for c in calls if c[0].endswith('motion_executor_v2.py'))
    assert 'interface:=fake0' in executor
    assert ('planned_neutral_move:=true' if realrobot else 'planned_neutral_move:=false') in executor
    assert not arm.exists() and stop.exists()
    # Parse and validate the captured argv with the production implementation,
    # without importing ROS or instantiating any control client.
    source=ast.parse((ROOT/'deploy/v70_go2_orin/v70_live_nav_fast.py').read_text(encoding='utf-8'))
    functions=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in {'parse_args','validate_args'}]
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+functions,type_ignores=[])
    ast.fix_missing_locations(module)
    sys.path.insert(0,str(ROOT/'deploy/v70_go2_orin'))
    from v70_closed_loop_core import active_history_scan_targets
    namespace={'argparse':argparse,'math':math,'Path':Path,
               'active_history_scan_targets':active_history_scan_targets}
    exec(compile(module,'production_launcher_arguments','exec'),namespace)
    previous=sys.argv
    try:
        sys.argv=planner
        namespace['validate_args'](namespace['parse_args']())
    finally:sys.argv=previous
