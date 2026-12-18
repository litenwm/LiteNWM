"""Tests for portable teach recordings, with no robot or model required."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "deploy/v70_go2_orin")]
from robot.prepare_long_route import prepare
from robot.preflight import check_route
from v70_long_route import check_package, digest
from v70_startup_alignment import StartupTarget, taught_turn_limit


@pytest.fixture
def recording(tmp_path):
    source = tmp_path / 'source'
    frames = source / 'path_frames'
    frames.mkdir(parents=True)
    rows = []
    for i in range(17):
        image = frames / f'frame_{i:06d}.jpg'
        Image.new('RGB', (64, 64), (12*i, 80, 120)).save(image)
        rows.append(dict(kind='frame', index=i, relative_path='path_frames/'+image.name,
                         sha256=digest(image), pose=dict(x_m=i/2, y_m=0., yaw_rad=0.)))
    (source / 'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    Image.new('RGB', (64, 64), 'green').save(source / 'goal.jpg')
    return source


def test_move_package_and_check_before_startup(recording, tmp_path, monkeypatch):
    manifest = prepare(recording, tmp_path / 'first', spacing=.5)
    assert str(recording) not in manifest.read_text()
    new = tmp_path / 'board'
    manifest.parent.rename(new)
    path = new / 'route.json'
    assert len(check_package(path, new/'goal.jpg', required=True)) == 17
    monkeypatch.delenv('V70_LONG_ROUTE', raising=False)
    assert check_route(path, 'shadow')
    monkeypatch.setenv('V70_LONG_ROUTE', '1')
    monkeypatch.setenv('V70_OPERATOR_STOP_ONLY', '1')
    assert check_route(path, 'shadow') == check_route(path, 'live') == []
    monkeypatch.setenv('V70_OPERATOR_STOP_ONLY', '0')
    assert check_route(path, 'live')
    with pytest.raises(FileExistsError):
        prepare(recording, new)


@pytest.mark.parametrize("name", ["path_frames/frame_000002.jpg", "goal.jpg", "frames.jsonl"])
def test_broken_package_is_not_a_single_goal(recording, tmp_path, name):
    path = prepare(recording, tmp_path/'pkg')
    (path.parent / name).write_bytes(b'invalid')
    with pytest.raises(ValueError):
        check_package(path, path.parent/'goal.jpg', required=True)


@pytest.mark.parametrize('sign', [-1, 1])
def test_taught_turn_needs_trusted_forward_geometry(sign):
    g = dict(enabled=True, route_intent_mode='future_path_tangent',
             odometry_progress=dict(trusted=True), route_intent_trusted=True,
             progress_anchor=1, route_intent_direction=sign,
             route_intent_left_m=sign*.2, route_intent_yaw_change_rad=sign*.3,
             route_intent_forward_m=1.)
    assert taught_turn_limit(g) == pytest.approx(sign*.3)
    for override in (dict(route_intent_left_m=-sign*.2), dict(route_intent_forward_m=0),
                     dict(odometry_progress=dict(trusted=False)), dict(route_intent_direction=0),
                     dict(progress_anchor=0), dict(route_intent_corridor_frames=[2, 9]),
                     dict(entry_heading_guard=True), dict(startup_relocalized=True)):
        assert taught_turn_limit({**g, **override}) is None


def test_no_second_turn_after_anchor_switch():
    target = StartupTarget(.45, 'goal', 'old', 3, sequence=18, anchor=4)
    job = SimpleNamespace(sequence=19, goal_sha256='goal', image_sha256=['new'],
                          interlock_generation=3)
    assert target.can_continue(job, 4)
    assert not target.can_continue(job, 5)
    assert not target.can_continue(job, None)
    job.interlock_generation += 1
    assert not target.can_continue(job, 4)


def test_partial_route_preserves_recording_indices(recording, tmp_path):
    path = prepare(recording, tmp_path/'partial', start_index=5)
    rows = [json.loads(line) for line in (path.parent/'frames.jsonl').read_text().splitlines()]
    assert [row['index'] for row in rows] == list(range(5,17))
    names = check_package(path, path.parent/'goal.jpg', required=True)
    assert names[0] == 'frame_000005.jpg' and names[-1] == 'frame_000016.jpg'
    assert digest(path.parent/'path_frames'/names[0]) == digest(recording/'path_frames'/names[0])


@pytest.mark.parametrize('value', [-1, 15, 17, True, 0.5])
def test_partial_route_rejects_invalid_start(recording, tmp_path, value):
    with pytest.raises(ValueError):
        prepare(recording, tmp_path/'invalid', start_index=value)
    assert not (tmp_path/'invalid').exists()
