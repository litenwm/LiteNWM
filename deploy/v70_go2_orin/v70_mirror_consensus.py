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
import os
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



def unanimous_side(plan):
    """Require the first yaw and the whole planned yaw to agree."""
    a = np.asarray(plan.get("selected_actions_h4"))
    if a.shape != (4, 3) or not np.isfinite(a).all():
        return 0
    head, total = a[0, 2], a[:, 2].sum()
    return int(np.sign(head)) if head * total > 0 else 0


def physical_preference(scores, support):
    """Return a sign only when paired physical rollouts agree across both views."""
    if scores.shape != (2,17,2,4) or support.shape != (17,):
        return 0
    pairs = np.flatnonzero(support[3:10] & support[10:17]) + 3
    if len(pairs) < 2 or not (support[1] and support[2]):
        return 0
    diff = scores[:,pairs+7] - scores[:,pairs]
    if not np.isfinite(diff).all():
        return 0
    # Both the average and a strict majority must agree at every horizon.
    # Avoid turning numerical ties into a directional cue.
    scale = np.maximum(1.,np.maximum(abs(scores[:,pairs+7]),abs(scores[:,pairs])))
    eps = 32 * np.finfo(np.float32).eps * scale
    for side in (1,-1):
        margin = side * diff - eps
        if (margin.mean(1)>0).all() and ((margin>0).sum(1)*2>len(pairs)).all():
            return side
    return 0


def prefer_peer(audit):
    """An independent LTWM preference may break a two-plan visual stalemate."""
    cue = audit.get('dino_pair') or {}
    motion = audit.get('startup_motion') or {}
    # Never override an accepted, centered, or contradictory patch bearing.
    if (cue.get('reason') != 'weak_matches' or cue.get('changed')
            or motion.get('reason') != 'no_physical_advantage'
            or motion.get('vote') != 0 or not motion.get('side')):
        return False
    if motion.get('physical_costs') is None:
        return False
    scores = np.asarray(motion['physical_costs'], dtype=float)
    support = np.isin(np.arange(17), motion.get('supported', []))
    preferred = physical_preference(scores, support)
    # Startup costs use the winning plan's native camera coordinate system.
    return preferred == -motion['side']


def plan_mirror_consensus(planner: Any, *, observations: Sequence[Image.Image],
                          goal_image: Image.Image, poses: Sequence[Any],
                          mode: str = "consensus",
                          neutral_taught_route: bool = False,
                          centered_visual: bool = False,
                          ltwm_direction: bool = False,
                          direction_config: Any = None,
                          initial_heading: Any = None,
                          amplitude: bool = False,
                          early_search: bool = False,
                          startup_motion: bool = False,
                          phases: bool = False,
                          execution_probe: Any = None,
                          bend_probe: Any = None,
                          arc_probe: bool = False,
                          turn_config: Any = None,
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
    # Only a rejected direct plan can use this exception. A centered target
    # carries no sign, so both views retain the same explicit lateral permission.
    centered_pair = (
        centered_visual and mode in ("fallback", "consensus")
        and bool(direct.get("abstained", True))
        and directional == ["fixed_pool_lateral_execution_authorized"]
    )
    if centered_pair:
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
        # Only consider the existing, fully accepted mirror pair at startup.
        if (startup_motion and mode == "consensus" and turn_config is not None
                and not (directional or neutral_taught_route or centered_pair or ltwm_direction)
                and os.environ.get("V70_DINO_PAIR", "0") == "1"
                and all(math.isfinite(audit[k]) for k in ("direct_energy", "mirrored_energy"))
                and all(p.get("live_execution_gate_filter_enabled")
                        and not (p.get("directional_recovery") or {}).get("selected")
                        for p in (direct, mirrored))):
            from v70_startup_alignment import startup_bearing
            other = direct if audit["source"] == "mirrored" else reflect_result(mirrored)
            side = unanimous_side(other)
            if side and unanimous_side(result) == -side:
                cue = startup_bearing(planner.startup_similarities(observations[-1], goal_image),
                                      continuing=False)
                switch = bool(cue.get("valid") and side * cue["bearing_rad"] > 0)
                audit["dino_pair"] = dict(changed=switch, original=audit["source"],
                                          reason=cue.get("reason"), yaw=cue.get("bearing_rad"))
                if switch:
                    result = other
                    audit["source"] = "direct" if audit["source"] == "mirrored" else "mirrored"
        if (ltwm_direction and mode == "consensus" and not centered_pair
                and not neutral_taught_route and not audit["direct_abstained"]
                and not audit["mirrored_abstained"]
                and math.isfinite(audit["direct_energy"]) and math.isfinite(audit["mirrored_energy"])):
            from v70_ltwm_direction import compare
            from v70_persistent_planner_fast import SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M
            replacement = compare(planner, (direct, mirrored), audit, SPACING_M,
                                  FAST_PATH_VISUAL_LATERAL_ENDPOINT_M, direction_config)
            if replacement is not None:
                native, flipped = replacement
                result = reflect_result(native) if flipped else native
    if turn_config is not None and not (directional or centered_pair or neutral_taught_route or ltwm_direction):
        from v70_turn_strength import refine
        from v70_persistent_planner_fast import SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M
        flipped = audit["source"] == "mirrored"
        native = mirrored if flipped else direct
        if amplitude:
            from v70_amplitude import compare
            update, info = None, dict(changed=False, reason="missing_pair")
            if mode == "consensus" and not native.get("abstained", True):
                update, info = compare(planner, native, direct if flipped else mirrored,
                                       mirror_poses(poses) if flipped else poses,
                                       poses if flipped else mirror_poses(poses), turn_config,
                                       **({} if execution_probe is None else dict(execution=execution_probe, early=early_search, phases=phases,
                                           bend_context=(*bend_probe, flipped) if bend_probe else None)))
                if startup_motion and phases and early_search and execution_probe:
                    from v70_startup_motion import refine_start
                    initial = native if update is None else update
                    replacement, audit["startup_motion"] = refine_start(
                        planner, (native, direct if flipped else mirrored),
                        (mirror_poses(poses) if flipped else poses,
                         poses if flipped else mirror_poses(poses)),
                        initial, info, turn_config, execution_probe,
                        lazy_start=(os.environ.get("V70_LAZY_START") == "1"
                                    and (audit.get("dino_pair") or {}).get("reason") != "weak_matches"))
                    if replacement is not None:
                        update = replacement
            audit["amplitude"] = info
        elif arc_probe:
            from v70_arc_probe import compare_arcs
            update, info = compare_arcs(
                planner, native, mirror_poses(poses) if flipped else poses, turn_config)
        else:
            update, info = refine(native, turn_config, SPACING_M, FAST_PATH_VISUAL_LATERAL_ENDPOINT_M)
        if not amplitude:
            audit["turn_strength"] = info
        if update is not None:
            result = reflect_result(update) if flipped else update
    if (startup_motion and mode == "consensus" and not directional
            and not (neutral_taught_route or centered_pair or ltwm_direction)
            and os.environ.get("V70_LTWM_PEER", "0") == "1"
            and prefer_peer(audit)):
        peer = direct if audit["source"] == "mirrored" else reflect_result(mirrored)
        native_sign = -1 if audit["source"] == "mirrored" else 1
        wanted = -native_sign * audit["startup_motion"]["side"]
        if (math.isfinite(_energy(result)) and math.isfinite(_energy(peer))
                and unanimous_side(result) == -wanted and unanimous_side(peer) == wanted):
            audit["ltwm_peer"] = dict(previous=audit["source"], side=wanted)
            result = peer
            audit["source"] = "direct" if native_sign < 0 else "mirrored"
    if (initial_heading is not None and mode == "consensus"
            and not (directional or neutral_taught_route or centered_pair or ltwm_direction)):
        from v70_view_heading import observe
        audit["heading"] = observe(planner,(direct,mirrored),(poses,mirror_poses(poses)),
                                   observations[-1],goal_image,*initial_heading)
    if centered_pair:
        audit["centered_visual_pair"] = True
    result = dict(result)
    result["mirror_consensus"] = audit
    return result
