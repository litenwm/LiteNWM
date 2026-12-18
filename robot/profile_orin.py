"""Time saved RGB inputs, with no ROS, camera, interlocks or motion client."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, nargs=4, required=True)
    parser.add_argument('--goal', type=Path, required=True)
    parser.add_argument('--poses', type=Path, help='Four aligned poses in offline_plan format. Default is stationary.')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--require-trt', action='store_true')
    parser.add_argument('--turn-pairs', action='store_true',
                        help='Compare full and lazy supplemental turn searches without motion.')
    args = parser.parse_args()
    if not 1 <= args.repeat <= 100:
        parser.error('repeat must be between 1 and 100')
    sys.path[:0] = [str(ROOT / sub) for sub in (
        '.', 'src', 'deploy/v70_go2_orin', 'external/visualnav-transformer/train',
        'external/diffusion_policy')]
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      V70_ACTION_TAIL_SUPPORT=str(ROOT/'runtime/v70_tridomain/action_support/coherent_turn_tail_v1.npz'))
    os.environ.setdefault('V70_LTWM_TRT', '1')
    if args.turn_pairs:
        try:
            args.window = float(os.environ['V70_PLANNING_WINDOW_S'])
            args.gain = float(os.environ['V70_FORWARD_GAIN'])
            if not (0.2 <= args.window <= 12 and 0 < args.gain <= 2):
                raise ValueError
        except (KeyError, ValueError):
            parser.error('Set calibrated V70_PLANNING_WINDOW_S and V70_FORWARD_GAIN')
        os.environ.setdefault('V70_DINO_TF32', '1')
    original = Path.home() / 'v70_runtime_accel/ltwm_trt/manifest.json'
    if not (ROOT/'runtime/tensorrt/manifest.json').is_file() and original.is_file():
        os.environ.setdefault('V70_LTWM_TRT_MANIFEST',str(original))

    from robot.preflight import check_assets
    errors = check_assets(ROOT)
    if errors:
        raise RuntimeError(errors)
    import torch
    from PIL import Image
    from v70_persistent_planner_fast import PersistentV70Planner, cem
    from v70_mirror_consensus import plan_mirror_consensus
    from v70_pose_features import PoseSample
    from v70_view_heading import locate

    frames = [Image.open(p).convert('RGB') for p in args.history]
    goal = Image.open(args.goal).convert('RGB')
    poses = ([PoseSample(**row) for row in json.loads(args.poses.read_text())]
             if args.poses else [PoseSample(i*.2,0.,0.,0.) for i in range(4)])
    if len(poses)!=4:
        parser.error('four poses required')
    cem.ITERATIONS = 3
    planner = PersistentV70Planner(device='cuda', enable_support_recovery=True,
                                   adaptive_cem=True, adaptive_cem_min_safe=2,
                                   enable_fixed_pool_fast_path=True, enable_dino_feature_cache=True)
    if args.turn_pairs:
        return profile_turn_pairs(planner, frames, goal, poses, args)
    rows = []
    for i in range(args.repeat + 1):
        # Repeated frames must not turn the entire benchmark into a cache lookup.
        planner._dino_feature_cache.clear()
        torch.cuda.synchronize()
        start = time.perf_counter()
        plan_mirror_consensus(planner, observations=frames, goal_image=goal, poses=poses,
                              mode='consensus', maximum_cem_iterations=3,
                              allow_abstention_resample=False)
        torch.cuda.synchronize()
        split = time.perf_counter()
        locate(planner, frames[-1], goal)
        torch.cuda.synchronize()
        end = time.perf_counter()
        engines = [bool(getattr(m['wm'], 'enabled', False)) for m in planner.ltwm_members]
        active = planner.ltwm_backend.startswith('tensorrt') and len(engines)==3 and all(engines)
        row = dict(warmup=i==0, consensus_s=split-start, crops_s=end-split,
                   trt_active=active, trt_members=engines)
        print(json.dumps(row), flush=True)
        if args.require_trt and not active:
            raise RuntimeError('Three active TensorRT members required. Check the engine manifest and device logs.')
        if i:
            rows.append(row)
    print(json.dumps(dict(stationary_default=args.poses is None, samples=len(rows),
                          max_crops_s=max(r['crops_s'] for r in rows),
                          max_consensus_s=max(r['consensus_s'] for r in rows),
                          consensus_over_4_5s=sum(r['consensus_s']>4.5 for r in rows),
                          trt_all=all(r['trt_active'] for r in rows)),allow_nan=False))
    return 0



def profile_turn_pairs(planner, frames, goal, poses, args):
    """Replay one fixed base pair per trial. Time only supplemental planning."""
    from dataclasses import replace
    from statistics import median
    import numpy as np
    import torch
    from v70_closed_loop_core import go2_live_action_follower_config
    from v70_mirror_consensus import mirror_image, mirror_poses, plan_mirror_consensus

    class Replay:
        def __init__(self, pair):
            self.results = iter(pair)

        def plan(self, **kwargs):
            return next(self.results).copy()

        def __getattr__(self, key):
            return getattr(planner, key)

    # Match the short live follower parameters consumed by the projection.
    cfg = replace(
        go2_live_action_follower_config(max_odom_age_s=.30),
        max_vx=.30, min_vx=.25, drive_kp=1.20, turn_tolerance_rad=.05,
        drive_realign_threshold_rad=.08, turn_arc_vx=0., turn_arc_max_distance_m=0.,
        continuous_forward_arc=True, continuous_forward_arc_max_yaw_rad=.27,
        continuous_forward_arc_max_vx=.24, continuous_forward_arc_completion_yaw_tolerance_rad=.13,
        drive_min_wz=.35, drive_steering_deadband_rad=.07, drive_braking_deceleration_mps2=0.,
        drive_completion_tolerance_m=.005, safety_block_timeout_s=1.20,
        drive_gait_commit_timeout_s=1., drive_gait_commit_min_progress_m=.04,
        no_progress_timeout_s=1.20)
    cfg.validate()
    os.environ.update(V70_DINO_PAIR='1', V70_LTWM_PEER='1')
    inputs = [(frames, goal, poses),
              ([mirror_image(x) for x in frames], mirror_image(goal), mirror_poses(poses))]
    times = [[], []]
    saved = 0
    for i in range(args.repeat + 1):
        planner._dino_feature_cache.clear()
        pair = [planner.plan(observations=f, goal_image=g, poses=p,
                             maximum_cem_iterations=3, allow_abstention_resample=True)
                for f, g, p in inputs]
        results, counts = {}, {}
        for lazy in ((0, 1) if i % 2 else (1, 0)):
            os.environ['V70_LAZY_TURN_PAIR'] = str(lazy)
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = plan_mirror_consensus(
                Replay(pair), observations=frames, goal_image=goal, poses=poses,
                amplitude=True, early_search=True, phases=True, startup_motion=True,
                execution_probe=(args.window, args.gain, .65, .30, .18),
                turn_config=cfg)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if i:
                times[lazy].append(elapsed)
            audit = out['mirror_consensus']
            amp = audit.get('amplitude') or {}
            counts[lazy] = sum((stage or {}).get('batches', 0)
                               for stage in (amp, amp.get('early'), amp.get('phases')))
            results[lazy] = (out, audit['source'], amp.get('slot'))
        active = (planner.ltwm_backend.startswith('tensorrt') and len(planner.ltwm_members) == 3
                  and all(getattr(m['wm'], 'enabled', False) for m in planner.ltwm_members))
        if args.require_trt and not active:
            raise RuntimeError('Three active TensorRT members required.')
        a, b = results[0][0], results[1][0]
        if (results[0][1:] != results[1][1:] or counts[1] > counts[0]
                or any(a.get(k) != b.get(k) for k in ('selection_reason', 'abstained'))
                or any(not np.array_equal(a.get(k), b.get(k))
                       for k in ('selected_actions_h4', 'selected_waypoints'))):
            raise RuntimeError('Turn search diverged on fixed inputs. Keep the full paired search.')
        if i:
            saved += counts[0] - counts[1]
            print(json.dumps(dict(full_s=times[0][-1], lazy_s=times[1][-1],
                                  full_batches=counts[0], lazy_batches=counts[1],
                                  trt_active=bool(active))), flush=True)
    print(json.dumps(dict(samples=args.repeat, saved_batches=saved,
                          median_full_s=median(times[0]), median_lazy_s=median(times[1]),
                          stationary_default=args.poses is None)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
