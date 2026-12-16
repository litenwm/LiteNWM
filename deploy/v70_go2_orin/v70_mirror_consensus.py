"""Left-right mirror consensus around an unchanged V70 planner.

The planner is run on the original observation and on its horizontal mirror
(images flipped, odometry reflected about the robot x axis). The mirrored
result is reflected back into the robot frame, and one of the two fully gated
selections is returned by a rule that commutes with mirroring. Weights,
candidate pools and every learned/physical gate are unchanged: each returned
action passed all gates in the world it was planned in.

Positive y and yaw are left. No ROS or motion API is imported here.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

MODES = ("off", "consensus", "fallback")

# Keys whose lateral components flip sign under a left-right reflection.
_ACTION_KEYS = ("selected_actions_h4", "selected_first_action",
                "fixed_pool_candidate_first_action")
_WAYPOINT_KEYS = ("selected_waypoints",)
_SCALAR_KEYS = ("fixed_pool_candidate_endpoint_y_m", "route_intent_direction", "visual_direction")
# Directional context that would have to be reflected as well; when any is
# present the planner is called once, exactly as without mirror consensus.
_DIRECTIONAL_KWARGS = ("route_intent_direction", "strict_route_intent",
                       "forced_recovery_actions",
                       "allow_taught_path_support_recovery",
                       "fixed_pool_lateral_execution_authorized",
                       "allow_directional_recovery")


def mirror_image(image: Image.Image) -> Image.Image:
    return ImageOps.mirror(image)


def mirror_poses(poses: Sequence[Any]) -> list[Any]:
    """Reflect world odometry about the x axis: (x, y, yaw) -> (x, -y, -yaw)."""
    return [type(p)(p.receive_time, p.x, -p.y, -p.yaw) for p in poses]


def _flip_last_axis(value: Any, columns: tuple[int, ...]) -> Any:
    array = np.array(value, copy=True)
    if array.ndim == 0 or array.shape[-1] <= max(columns):
        return value
    for column in columns:
        array[..., column] = -array[..., column]
    return array


def reflect_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of a mirrored-input result in the robot frame."""
    out = dict(result)
    for key in _ACTION_KEYS:
        if key in out and out[key] is not None:
            out[key] = _flip_last_axis(out[key], (1, 2))
    for key in _WAYPOINT_KEYS:
        if key in out and out[key] is not None:
            out[key] = _flip_last_axis(out[key], (1,))
    for key in _SCALAR_KEYS:
        if isinstance(out.get(key), (int, float)) and not isinstance(out[key], bool):
            out[key] = -out[key]
    return out


def _energy(result: dict[str, Any]) -> float:
    if bool(result.get("abstained", True)):
        return math.inf
    value = float(result.get("archive_energy", math.inf))
    return value if math.isfinite(value) else math.inf


def choose(direct: dict[str, Any], reflected: dict[str, Any] | None,
           mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick one gated selection; the rule is symmetric under mirroring."""
    e_direct = _energy(direct)
    audit: dict[str, Any] = {"mode": mode, "direct_energy": e_direct,
                             "direct_abstained": bool(direct.get("abstained", True))}
    if reflected is None:
        audit.update(source="direct", mirrored_evaluated=False)
        return direct, audit
    e_mirror = _energy(reflected)
    audit.update(mirrored_evaluated=True, mirrored_energy=e_mirror,
                 mirrored_abstained=bool(reflected.get("abstained", True)))
    if math.isinf(e_direct) and math.isinf(e_mirror):
        audit["source"] = "direct"
        return direct, audit
    # Lower conservative energy wins. Exact ties keep the direct plan.
    if e_mirror < e_direct:
        audit["source"] = "mirrored"
        return reflected, audit
    audit["source"] = "direct"
    return direct, audit


def plan_mirror_consensus(planner: Any, *, observations: Sequence[Image.Image],
                          goal_image: Image.Image, poses: Sequence[Any],
                          mode: str = "consensus",
                          neutral_taught_route: bool = False,
                          **kwargs: Any) -> dict[str, Any]:
    """Run ``planner.plan`` with optional mirror consensus.

    ``consensus`` always plans both worlds (about 2x planning time).
    ``fallback`` plans the mirror only when the direct plan abstains.
    """
    if mode not in MODES:
        raise ValueError(f"mirror consensus mode must be one of {MODES}")
    direct = planner.plan(observations=observations, goal_image=goal_image,
                          poses=poses, **kwargs)
    directional = [k for k in _DIRECTIONAL_KWARGS if kwargs.get(k)]
    # Support pool authorization carries no sign. Only the explicit long-route
    # profile may mirror it, with the same authorization in both worlds.
    if neutral_taught_route and directional == ["allow_taught_path_support_recovery"]:
        directional = []
    if mode == "off" or directional or (
            mode == "fallback" and not bool(direct.get("abstained", True))):
        result, audit = choose(direct, None, mode)
        if directional:
            audit["skipped_for_directional_context"] = directional
    else:
        mirrored = planner.plan(
            observations=[mirror_image(image) for image in observations],
            goal_image=mirror_image(goal_image), poses=mirror_poses(poses),
            **kwargs)
        result, audit = choose(direct, reflect_result(mirrored), mode)
    result = dict(result)
    result["mirror_consensus"] = audit
    return result
