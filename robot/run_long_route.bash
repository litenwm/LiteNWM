#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 2 || ( "$1" != shadow && "$1" != live ) ]]; then
    echo 'usage: bash robot/run_long_route.bash shadow|live /path/to/route.json' >&2
    exit 2
fi
export V70_LONG_ROUTE=1
export V70_PLANNER_ENTRYPOINT=deploy/v70_go2_orin/v70_live_nav_fast.py
export V70_OPERATOR_STOP_ONLY=0
export V70_STARTUP_ALIGNMENT="${V70_STARTUP_ALIGNMENT:-1}"
export V70_MIRROR_CONSENSUS="${V70_MIRROR_CONSENSUS:-consensus}"
# Route changes need stationary observations and no unobserved bridge motion.
export V70_ROLLING_PLAN_PREFETCH=0 V70_SETTLE_PLAN_PREFETCH=0
if [[ "$1" == live ]]; then
    export V70_OPERATOR_STOP_ONLY=1
    if [[ "${V70_LONG_SEGMENT_PREFETCH:-0}" == 1 ]]; then
        export V70_ROLLING_PLAN_PREFETCH=1 V70_WAIT_FOR_PREFETCH=1
    fi
    if [[ "${V70_OPERATOR_STOP_ACK:-}" != I_WILL_STOP_THE_ROBOT_MANUALLY ]]; then
        echo "Long routes require the manual stop acknowledgement (see robot/LONG_ROUTE.md)." >&2
        exit 2
    fi
fi
exec bash "$ROOT/robot/run_go2.bash" "$1" "$(realpath "$2")"
