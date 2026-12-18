"""A missing view may only prove rejection. Positive votes need all inputs."""
from types import SimpleNamespace as Struct

import numpy as np
import pytest

import v70_startup_motion as startup
import v70_view_heading as vh


def test_startup_physical_early_reject_is_monotone():
    rng = np.random.default_rng(304)
    cfg = Struct(drive_completion_tolerance_m=.005, turn_tolerance_rad=.05)
    physical = rng.standard_normal((17, 4, 3))
    live = list(range(1, 17))
    joint = skips = 0
    for i in range(320):
        values = rng.normal(size=(2, 17, 2, 4))
        values[:, [1, 2]] += 2
        masks = rng.random((2, 17)) > .10
        side, vote = rng.integers(-1, 2, size=2)
        single = startup.choose(values[:1], masks[0], physical, live, cfg, side, vote)
        full = startup.choose(values, masks.all(0), physical, live, cfg, side, vote)
        assert set(full) <= set(single)
        joint += bool(full)
        skips += not single
    assert joint and skips


@pytest.mark.parametrize('side', [-1, 1])
def test_first_scale_has_no_authority(side):
    scores = np.zeros((2, 2, 2, 3))
    scores[:, :, 0, 1-side] = 1.
    assert vh._unanimous_side(scores[:, :, :1]) == side
    # The second scale votes the other way.
    scores[:, :, 1, 1+side] = 1.
    assert vh.classify(scores) == 0
    scores[:, :, 0] = 0.
    assert vh._unanimous_side(scores[:, :, :1]) == vh.classify(scores) == 0


@pytest.mark.parametrize("lazy,first", [(False, True), (True, False), (True, True)])
def test_crop_batches_and_final_vote(monkeypatch, lazy, first):
    import torch
    import v70_persistent_planner_fast as pp
    from PIL import Image
    calls = []
    def encode(*, pixel_values):
        calls.append(len(pixel_values))
        # Two descriptors share the same deterministic feature.
        val = pixel_values[:, 0, 0, 0]
        out = torch.stack((val, 1.-val), dim=-1)
        return Struct(last_hidden_state=out[:, None].repeat(1, 2, 1))
    monkeypatch.setattr(pp, 'extract_dinov3_patch_tokens', lambda x: x[:, 1:])
    planner = Struct(device="cpu", dino_backbone=encode)
    image = Image.new("RGB", (40, 30))
    for expected, second in [(1, [1, 0, 0]), (0, [0, 0, 1])]:
        calls.clear()
        vals = iter([1] + ([1, 0, 0] if first else [0, 1, 0]) + second)
        monkeypatch.setattr(pp, "preprocess_pil", lambda im: torch.full((3, 4, 4), float(next(vals))))
        result = vh.locate(planner, image, image, lazy)
        assert result["side"] == (expected if first else 0)
        assert calls == ([4, 4] if lazy and not first else [4, 4, 4, 2])


@pytest.mark.parametrize("seq,motion,settle,flag,quick", [
    (0, False, False, "1", True), (0, False, False, "0", False),
    (0, True, False, "1", False), (0, False, True, "1", False),
    (1, False, False, "1", False)])
def test_start_only(monkeypatch, seq, motion, settle, flag, quick):
    monkeypatch.setenv("V70_LAZY_START", flag)
    monkeypatch.setattr(vh, 'locate', lambda *args: len(args) == 4)
    job = Struct(sequence=seq, motion_prefetch=motion, settle_prefetch=settle)
    assert vh._optional_location(None, None, None, job) == quick
