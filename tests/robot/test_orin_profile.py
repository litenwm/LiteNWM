"""Exercise the read-only branches with a stub interpreter and no ROS publishers."""
import os
from pathlib import Path
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('route', ['single','long'])
@pytest.mark.parametrize('mode', ['check','sensors','live'])
def test_board_preflight(tmp_path,route,mode):
    setup = tmp_path/'overlay.bash'
    setup.write_text('export TEST_OVERLAY=loaded\n')
    goal = tmp_path/'route.json'
    goal.write_text('{}')
    tool = tmp_path/'stub'
    tool.write_text("""#!/usr/bin/env bash
echo "$TEST_OVERLAY $RMW_IMPLEMENTATION $CYCLONEDDS_URI $V70_LONG_ROUTE $V70_FLOOR_REVIEW $V70_CLOUD_TOPIC $*"
""")
    tool.chmod(0o755)
    env = dict(PATH=os.environ['PATH'],HOME=str(tmp_path),V70_ROS_SETUP=str(setup),
               V70_SENSOR_SETUP=str(setup), V70_PYTHON=str(tool),
               V70_INTERFACE='test0',V70_CLOUD_TOPIC='/test/xyz',
               V70_OUTPUT_DIR=str(tmp_path/'report'))
    if mode == 'sensors':
        env['V70_OPERATOR_POSTURE']='standing'
    result = subprocess.run(['bash',str(ROOT/'robot/run_orin.bash'),route,mode,str(goal)],
                            env=env, capture_output=True, text=True,timeout=10)
    if mode == 'live':
        assert result.returncode != 0 and 'acknowledgement' in result.stderr
        assert not result.stdout
        return
    assert result.returncode == 0, result.stderr
    assert 'loaded rmw_cyclonedds_cpp' in result.stdout
    assert 'name="test0"' in result.stdout
    assert ('1 0' if route=='long' else '0 1') + ' /test/xyz robot/preflight.py' in result.stdout
    assert ('v70_sensor_preflight.py' in result.stdout) == (mode=='sensors')
    assert 'motion_executor' not in result.stdout and 'sport_lease' not in result.stdout
