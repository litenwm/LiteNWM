#!/usr/bin/env bash
# Read-only readiness check for a single image goal. Does not start ROS nodes.
set -euo pipefail
if [[ $# != 2 || ( "$1" != board && "$1" != offline ) ]]; then
    echo "usage: bash robot/check_prefetch.bash board|offline /path/to/single_goal.json" >&2
    exit 2
fi
MANIFEST="$(realpath "$2")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1
export V70_OPERATOR_STOP_ONLY=1 V70_EXECUTION_POLICY=realrobot V70_LONG_ROUTE=0
export V70_DINO_TF32=1 V70_NOMAD_CONTEXT_REUSE=1 V70_CEM_BREAK_MIN_SAFE=1
export V70_LTWM_TRT="${V70_LTWM_TRT:-1}"
PY="${V70_PYTHON:-$(command -v python3)}"
source deploy/v70_go2_orin/orin_env.sh
for f in robot/run_go2.bash deploy/v70_go2_orin/run_v70_{single_goal,closed_loop}.bash; do
    bash -n "$f"
done
grep -q -- '--wait-for-prefetch' deploy/v70_go2_orin/v70_live_nav_fast.py
grep -q -- 'V70_WAIT_FOR_PREFETCH' deploy/v70_go2_orin/run_v70_closed_loop.bash
CHECK=(--assets --route "$MANIFEST" --mode live)
if [[ "$1" == board ]]; then
    CHECK+=(--hardware)
fi
"$PY" robot/preflight.py "${CHECK[@]}"
"$PY" - "$MANIFEST" "$1" <<'PY'
import sys, time, json, os
from pathlib import Path
from PIL import Image
import torch
from v70_closed_loop_core import RouteManifest
from v70_pose_features import PoseSample
from v70_persistent_planner_fast import PersistentV70Planner, cem
from v70_mirror_consensus import plan_mirror_consensus
goal = RouteManifest.load(Path(sys.argv[1]), require_calibrated=False).goals[0]
image = Image.open(goal.image).convert('RGB')
cem.ITERATIONS = 3
planner = PersistentV70Planner(enable_support_recovery=True,
    enable_reference_intent_guard=False, adaptive_cem=True, adaptive_cem_min_safe=2,
    enable_fixed_pool_fast_path=True, enable_dino_feature_cache=True)
print(json.dumps(dict(check=sys.argv[2], backend=planner.ltwm_backend,
                      trt_error=planner.ltwm_backend_error, device=torch.cuda.get_device_name(),
                      seed=planner.nomad_seed, motion_commands=False)), flush=True)
# Static frames exercise model loading and inference only. No navigation score.
poses = [PoseSample(1.+i*.2, 0., 0., 0.) for i in range(4)]
torch.cuda.synchronize()
start = time.monotonic()
result = plan_mirror_consensus(planner, observations=[image.copy() for _ in poses],
    goal_image=image, poses=poses, mode='fallback', maximum_cem_iterations=3,
    allow_abstention_resample=True)
torch.cuda.synchronize()
print(json.dumps(dict(static_inference_s=round(time.monotonic()-start,3),
                      abstained=bool(result.get('abstained')), check='model_inference_only')))
if sys.argv[2]=='board' and os.environ['V70_LTWM_TRT']=='1' and not planner.ltwm_backend.startswith('tensorrt'):
    raise SystemExit('Requested TensorRT backend unavailable; board timing unverified')
PY
