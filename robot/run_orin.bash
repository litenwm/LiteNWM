#!/usr/bin/env bash
# Explicit, board-specific entry. Never create an interlock or infer posture.
set -euo pipefail
die() { echo "$*" >&2; exit 2; }
[[ $# == 3 && ( "$1" == single || "$1" == long ) &&
   ( "$2" == check || "$2" == sensors || "$2" == shadow || "$2" == live ) &&
   "$3" == /* && -f "$3" ]] || die "usage: bash robot/run_orin.bash single|long check|sensors|shadow|live /absolute/manifest.json"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export V70_ORIN_ROOT="$ROOT"
export PYTHONPATH="$ROOT/external/visualnav-transformer/train:$ROOT/external/diffusion_policy${PYTHONPATH:+:$PYTHONPATH}"
export V70_ACTION_TAIL_SUPPORT="$ROOT/runtime/v70_tridomain/action_support/coherent_turn_tail_v1.npz"
# Prefer a freshly built local engine, then the board's existing sealed ensemble.
export V70_LTWM_TRT="${V70_LTWM_TRT:-1}"
if [[ -z "${V70_LTWM_TRT_MANIFEST:-}" ]]; then
    if [[ -f "$ROOT/runtime/tensorrt/manifest.json" ]]; then
        export V70_LTWM_TRT_MANIFEST="$ROOT/runtime/tensorrt/manifest.json"
    elif [[ -f "$HOME/v70_runtime_accel/ltwm_trt/manifest.json" ]]; then
        export V70_LTWM_TRT_MANIFEST="$HOME/v70_runtime_accel/ltwm_trt/manifest.json"
    fi
fi
export V70_PYTHON="${V70_PYTHON:-$HOME/venvs/v70-tridomain-orin/bin/python}"
export V70_ROS_SETUP="${V70_ROS_SETUP:-/opt/ros/humble/setup.bash}"
export V70_SENSOR_SETUP="${V70_SENSOR_SETUP:-$HOME/jp6_legacy_ws/install/setup.bash}"
[[ -x "$V70_PYTHON" && -f "$V70_ROS_SETUP" && -f "$V70_SENSOR_SETUP" ]] || die "Check V70_PYTHON, V70_ROS_SETUP and V70_SENSOR_SETUP on the Orin"
export V70_INTERFACE="${V70_INTERFACE:-enP8p1s0}"
[[ "$V70_INTERFACE" =~ ^[a-zA-Z0-9_.-]+$ ]] || die "Invalid board interface"
export V70_EXPECTED_IP="${V70_EXPECTED_IP:-192.168.123.18}"
export V70_ODOM_TOPIC="${V70_ODOM_TOPIC:-/utlidar/robot_odom}"
export V70_CLOUD_TOPIC="${V70_CLOUD_TOPIC:-/utlidar/cloud_base}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
[[ "$RMW_IMPLEMENTATION" == rmw_cyclonedds_cpp ]] || die "Use CycloneDDS for navigation. The executor starts its own Fast DDS process."
if [[ -z "${CYCLONEDDS_URI:-}" ]]; then
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$V70_INTERFACE\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
fi
export V70_EXECUTION_POLICY=realrobot V70_MIRROR_CONSENSUS=consensus
export V70_STARTUP_ALIGNMENT=1 V70_LONG_ROUTE=0 V70_OPERATOR_STOP_ONLY=0
export V70_ROLLING_PLAN_PREFETCH=0 V70_SETTLE_PLAN_PREFETCH=0 V70_WAIT_FOR_PREFETCH=0
export V70_LTWM_EARLY_SEARCH=0 V70_LTWM_PHASES=0 V70_LTWM_STARTUP_MOTION=0
export V70_LTWM_DIRECTION=0 V70_LTWM_ARC_PROBE=0 V70_LTWM_TURN_STRENGTH=0
export V70_ROLLING_REVIEW=0 V70_CORRIDOR_AXIS=0 V70_CURVE_REQUIRE_PROGRESS=0
export V70_DINO_PAIR=0 V70_LTWM_PEER=0 V70_LTWM_ALIGN=0 V70_FLANK_CHECK=0
export V70_TANGENT_CHECK=0 V70_HANDOFF_CLEARANCE=0 V70_FLOOR_REVIEW=0
export V70_CURVE_TRACKING=0 V70_CURVE_PROGRESS_GUARD=0 V70_CURVE_FRESH_CHECK=0
export V70_CURVE_COMMON_ARC=0 V70_CURVE_TIMING=0
export V70_TURN_LOOKAHEAD=0 V70_CENTERED_FALLBACK=0 V70_MODEL_BEARING=0
export V70_PLANNER_ENTRYPOINT=deploy/v70_go2_orin/v70_live_nav_fast.py
export V70_SHADOW_ONCE=1
export V70_ACTIVE_HISTORY_SCAN=0 V70_SCAN_ONLY=0
if [[ "$2" == live ]]; then
    [[ "${V70_OPERATOR_STOP_ACK:-}" == I_WILL_STOP_THE_ROBOT_MANUALLY &&
       "${V70_OPERATOR_POSTURE:-}" == standing ]] || die "Manual stop acknowledgement and standing declaration required"
    export V70_OPERATOR_STOP_ONLY=1
fi
entry=robot/run_go2.bash
if [[ "$1" != single || "$2" != live ]]; then
    unset V70_CLEAR_STEP V70_LAZY_TURN_PAIR V70_SHORT_BLOCK_RETRY V70_LAZY_START
fi
if [[ "$1" == long ]]; then
    export V70_LONG_ROUTE=1
    entry=robot/run_long_route.bash
else
    export V70_PREFETCH_RESERVE_S="${V70_PREFETCH_RESERVE_S:-1.5}"
    export V70_FLOOR_REVIEW=1
    export V70_TURN_LOOKAHEAD=1 V70_CENTERED_FALLBACK=1 V70_MODEL_BEARING=1
    if [[ "$2" == live ]]; then
        export V70_CLEAR_STEP="${V70_CLEAR_STEP:-1}"
        [[ "$V70_CLEAR_STEP" == 0 || "$V70_CLEAR_STEP" == 1 ]] || die "Invalid V70_CLEAR_STEP"
        export V70_LAZY_START="${V70_LAZY_START:-1}"
        [[ "$V70_LAZY_START" == 0 || "$V70_LAZY_START" == 1 ]] || die "Invalid V70_LAZY_START"
        export V70_SHORT_BLOCK_RETRY="${V70_SHORT_BLOCK_RETRY:-1}"
        [[ "$V70_SHORT_BLOCK_RETRY" == 0 || "$V70_SHORT_BLOCK_RETRY" == 1 ]] || die "Invalid V70_SHORT_BLOCK_RETRY"
        export V70_LAZY_TURN_PAIR="${V70_LAZY_TURN_PAIR:-1}"
        [[ "$V70_LAZY_TURN_PAIR" == 0 || "$V70_LAZY_TURN_PAIR" == 1 ]] || die "Invalid V70_LAZY_TURN_PAIR"
        : "${V70_PLANNING_WINDOW_S:?Set V70_PLANNING_WINDOW_S from device calibration}"
        : "${V70_FORWARD_GAIN:?Set V70_FORWARD_GAIN from device calibration}"
        export V70_DINO_PAIR=1 V70_LTWM_PEER=1 V70_LTWM_ALIGN=1 V70_FLANK_CHECK=1
        export V70_TANGENT_CHECK=1 V70_HANDOFF_CLEARANCE=1
        export V70_LTWM_EARLY_SEARCH=1 V70_LTWM_PHASES=1 V70_LTWM_STARTUP_MOTION=1
        export V70_CURVE_TRACKING=1 V70_CURVE_PROGRESS_GUARD=1 V70_CURVE_FRESH_CHECK=1
        export V70_CURVE_COMMON_ARC=1 V70_CURVE_TIMING=1
        export V70_ROLLING_PLAN_PREFETCH=1 V70_SETTLE_PLAN_PREFETCH=1 V70_WAIT_FOR_PREFETCH=1
    fi
fi
if [[ "$2" == check || "$2" == sensors ]]; then
    source deploy/v70_go2_orin/orin_env.sh
    "$V70_PYTHON" robot/preflight.py --assets --hardware --route "$3" --mode shadow
    [[ "$2" == sensors ]] || exit 0
    [[ "${V70_OPERATOR_POSTURE:-}" == standing ]] || die "Standing declaration required"
    [[ -n "${V70_OUTPUT_DIR:-}" && "$V70_OUTPUT_DIR" == /* ]] || die "Set V70_OUTPUT_DIR to a new absolute path"
    mkdir -- "$V70_OUTPUT_DIR"
    exec "$V70_PYTHON" deploy/v70_go2_orin/v70_sensor_preflight.py \
        --interface "$V70_INTERFACE" --expected-ip "$V70_EXPECTED_IP" \
        --odom-topic "$V70_ODOM_TOPIC" --cloud-topic "$V70_CLOUD_TOPIC" \
        --posture "$V70_OPERATOR_POSTURE" --duration-s 5 \
        --stop-file "${GO2_NAV_STOP_FILE:-/tmp/go2_nav_stop}" \
        --arm-file "${GO2_MOTION_ARM_FILE:-/run/go2-safety/ARMED}" \
        --output "$V70_OUTPUT_DIR/standing_preflight.json"
fi
exec bash "$entry" "$2" "$3"
