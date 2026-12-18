#!/usr/bin/env python3
"""Scene-generic visual bearing evidence for image-goal navigation.

This module never changes an action.  It only estimates whether a goal image
is currently represented on the left or right of the latest camera frames.
The planner remains responsible for selecting an action from the V70 pool.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image


CAMERA_HORIZONTAL_FOV_RAD = float(np.deg2rad(69.0))


def _wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


def _match(similarity: np.ndarray) -> dict:
    """Vote with central goal patches, rejecting collapsed or ambiguous matches."""
    side = math.isqrt(len(similarity))
    col = np.arange(side * side) % side
    middle = (side - 1) / 2
    # Use the central half of the image, independent of object category.
    roi = np.abs(np.arange(side) - middle) < side / 4
    src = np.flatnonzero(np.outer(roi, roi))
    scores = similarity[src]
    dst = scores.argmax(axis=1)
    center = float(np.median(col[dst]))
    sign = np.sign(center - middle)
    if not sign:
        return {"valid": False, "reason": "centered"}
    # Require a majority cluster within two patch columns on the 14x14 grid.
    cluster = np.abs(col[dst] - center) <= side / 6
    best = scores[np.arange(len(src)), dst]
    other = scores[:, (col - middle) * sign < 0].max(axis=1)
    reciprocal = similarity.argmax(axis=0)[dst] == src
    shift = float(np.median(col[dst] - col[src])) / side
    valid = bool(
        cluster.mean() >= 0.60
        and np.unique(dst[cluster]).size >= 3
        and np.unique(dst[cluster] // side).size >= 2
        and (cluster & reciprocal).sum() >= 2
        and np.median(best) >= 0.20
        and np.median(best - other) >= 0.05
        and sign * shift >= 0.125
    )
    return {
        "valid": valid, "offset": (center - middle) / side,
        "support": float(cluster.mean()), "shift": shift,
        "reciprocal": int((cluster & reciprocal).sum()),
    }


def patch_bearing(similarities: np.ndarray, *, continuing: bool = False) -> dict:
    """Input is two goal-to-current cosine matrices, original and reflected."""
    if similarities.shape != (2, 196, 196) or not np.isfinite(similarities).all():
        return {"valid": False, "reason": "invalid_features"}
    direct, mirror = map(_match, similarities)
    audit = {"valid": False, "direct": direct, "mirror": mirror}
    if not direct["valid"] or not mirror["valid"]:
        return {**audit, "reason": "weak_matches"}
    x, y = direct["offset"], -mirror["offset"]
    if x * y <= 0 or abs(x - y) > 0.10:
        return {**audit, "reason": "mirror_disagreement"}
    if min(abs(x), abs(y)) < (0.18 if continuing else 0.25):
        return {**audit, "reason": "small_offset"}
    # Image x increases to the right, robot yaw increases to the left.
    return {**audit, "valid": True, "reason": "agreed",
            "bearing_rad": math.atan(-(x + y) * math.tan(CAMERA_HORIZONTAL_FOV_RAD / 2))}


def _pose_corrected_bearing(
    center_x_norm: float,
    yaw_offset_rad: float,
    target_center_x_norm: float = 0.5,
) -> tuple[float, float]:
    camera_bearing = (
        float(target_center_x_norm) - float(center_x_norm)
    ) * CAMERA_HORIZONTAL_FOV_RAD
    bearing = _wrap_angle(float(yaw_offset_rad) + camera_bearing)
    corrected_center = 0.5 - bearing / CAMERA_HORIZONTAL_FOV_RAD
    return bearing, corrected_center


def _gray(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _normalized_goal_roi(
    roi: Sequence[float] | None,
) -> tuple[float, float, float, float] | None:
    """Validate a hash-bound target crop expressed in normalized pixels."""

    if roi is None:
        return None
    values = tuple(float(value) for value in roi)
    if len(values) != 4 or not np.isfinite(values).all():
        raise ValueError("goal ROI must contain four finite values")
    left, top, right, bottom = values
    if not (
        0.0 <= left < right <= 1.0
        and 0.0 <= top < bottom <= 1.0
        and right - left >= 0.08
        and bottom - top >= 0.08
    ):
        raise ValueError("goal ROI is outside the normalized image bounds")
    return left, top, right, bottom


def _crop_goal_roi(
    goal_image: Image.Image,
    roi: tuple[float, float, float, float],
) -> Image.Image:
    width, height = goal_image.size
    left, top, right, bottom = roi
    box = (
        max(0, min(width - 1, int(round(left * width)))),
        max(0, min(height - 1, int(round(top * height)))),
        max(1, min(width, int(round(right * width)))),
        max(1, min(height, int(round(bottom * height)))),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("goal ROI collapsed after pixel conversion")
    return goal_image.crop(box)



def distinct_matches(matcher, source, target):
    """One vote per physical point, including multi-orientation SIFT keypoints."""
    src, a = source
    dst, b = target
    forward = matcher.knnMatch(a, b, k=2)
    candidates = [p[0] for p in forward
                  if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
    if not candidates:
        return []
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(b, a)}
    used_src, used_dst = set(), set()
    pairs = []
    for m in sorted(candidates, key=lambda item: item.distance):
        if reverse.get(m.trainIdx) != m.queryIdx:
            continue
        left, right = src[m.queryIdx].pt, dst[m.trainIdx].pt
        if left in used_src or right in used_dst:
            continue
        used_src.add(left)
        used_dst.add(right)
        pairs.append(m)
    return pairs


def valid_projection(corners: np.ndarray) -> bool:
    """The visible image plane must preserve orientation and convexity."""
    polygon = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    return bool(
        len(polygon) == 4 and np.isfinite(polygon).all()
        and cv2.isContourConvex(polygon)
        and cv2.contourArea(polygon, oriented=True) > 0.0
    )


def _one_frame(
    goal_gray: np.ndarray,
    goal_keypoints: list[Any],
    goal_descriptors: np.ndarray,
    observation: Image.Image,
    *,
    frame_index: int,
    lateral_deadband: float,
) -> dict[str, Any]:
    observation_gray = _gray(observation)
    sift = cv2.SIFT_create(nfeatures=1200)
    observation_keypoints, observation_descriptors = sift.detectAndCompute(
        observation_gray,
        None,
    )
    if observation_descriptors is None or len(observation_keypoints) < 8:
        return {
            "frame_index": frame_index,
            "valid": False,
            "reason": "observation_descriptors_missing",
            "direction": 0,
        }

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    good = distinct_matches(
        matcher, (goal_keypoints, goal_descriptors),
        (observation_keypoints, observation_descriptors),
    )
    if len(good) < 6:
        return {
            "frame_index": frame_index,
            "valid": False,
            "reason": "insufficient_ratio_matches",
            "matches": len(good),
            "direction": 0,
        }

    source_points = np.float32(
        [goal_keypoints[m.queryIdx].pt for m in good]
    ).reshape(-1, 1, 2)
    destination_points = np.float32(
        [observation_keypoints[m.trainIdx].pt for m in good]
    ).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(
        source_points,
        destination_points,
        cv2.RANSAC,
        5.0,
    )
    if homography is None or mask is None:
        return {
            "frame_index": frame_index,
            "valid": False,
            "reason": "homography_failed",
            "matches": len(good),
            "direction": 0,
        }

    inliers = int(np.asarray(mask, dtype=np.uint8).sum())
    inlier_ratio = float(inliers / max(1, len(good)))
    if inliers < 6 or inlier_ratio < 0.35:
        return {
            "frame_index": frame_index,
            "valid": False,
            "reason": "weak_homography",
            "matches": len(good),
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
            "direction": 0,
        }

    goal_height, goal_width = goal_gray.shape[:2]
    observation_height, observation_width = observation_gray.shape[:2]
    goal_center = np.float32(
        [[[0.5 * goal_width, 0.5 * goal_height]]]
    )
    projected_center = cv2.perspectiveTransform(
        goal_center,
        homography,
    )[0, 0]
    median_x = float(
        np.median(destination_points[np.asarray(mask).ravel() > 0, 0, 0])
    )
    median_x_norm = median_x / max(1.0, float(observation_width))
    homography_center_x_norm = float(
        projected_center[0] / max(1.0, float(observation_width))
    )
    center_x = float(projected_center[0])
    if (
        not np.isfinite(center_x)
        or center_x < 0.0
        or center_x > observation_width
        or not np.isfinite(homography_center_x_norm)
    ):
        return {
            "frame_index": frame_index,
            "valid": False,
            "reason": "projected_center_out_of_frame",
            "matches": len(good),
            "inliers": inliers,
            "inlier_ratio": inlier_ratio,
            "homography_center_x_norm": homography_center_x_norm,
            "median_match_x_norm": median_x_norm,
            "direction": 0,
        }
    center_x_norm = center_x / max(1.0, float(observation_width))
    goal_corners = np.float32(
        [[
            [0.0, 0.0],
            [float(goal_width), 0.0],
            [float(goal_width), float(goal_height)],
            [0.0, float(goal_height)],
        ]]
    )
    projected_corners = cv2.perspectiveTransform(
        goal_corners,
        homography,
    )[0]
    if not valid_projection(projected_corners):
        return {"frame_index": frame_index, "valid": False, "direction": 0,
                "reason": "invalid_projection", "inliers": inliers}
    candidate_fraction = cv2.contourArea(projected_corners) / max(
        1.0, float(observation_width * observation_height)
    )
    projected_area_fraction = candidate_fraction if 0.0 < candidate_fraction <= 1.5 else None
    if center_x_norm >= 0.5 + lateral_deadband:
        direction = -1
    elif center_x_norm <= 0.5 - lateral_deadband:
        direction = 1
    else:
        direction = 0

    return {
        "frame_index": frame_index,
        "valid": True,
        "reason": "robust_homography",
        "matches": len(good),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "projected_center_x_norm": center_x_norm,
        "homography_center_x_norm": homography_center_x_norm,
        "median_match_x_norm": median_x_norm,
        "projected_area_fraction": projected_area_fraction,
        "direction": direction,
        "direction_name": (
            "right" if direction < 0
            else "left" if direction > 0
            else "center"
        ),
    }


def confirmed_bearing(frames, direction: int) -> float | None:
    """Estimate current angular error only from a consistent, fresh track.

    Reprojected horizontal positions already account for camera yaw. Restrict
    the magnitude to the newest estimate when the target approaches center.
    No depth, target class or preferred steering side is assumed.
    """
    if direction not in (-1, 1) or len(frames) < 2:
        return None
    pair = frames[-2:]
    if not all(f.get("valid") and f.get("direction") == direction for f in pair):
        return None
    if any(f.get("valid") and f.get("direction") == -direction for f in frames):
        return None
    angles = [f.get("bearing_rad") for f in frames
              if f.get("valid") and f.get("direction") == direction]
    if not all(isinstance(a, (int, float)) and math.isfinite(a)
               and 0 < direction * a <= CAMERA_HORIZONTAL_FOV_RAD / 2 for a in angles):
        return None
    return float(direction * min(abs(angles[-1]), abs(float(np.median(angles)))))


def estimate_goal_visual_bearing(
    goal_image: Image.Image,
    observations: Sequence[Image.Image],
    *,
    lateral_deadband: float = 0.10,
    observation_yaw_offsets_rad: Sequence[float] | None = None,
    goal_roi_norm: Sequence[float] | None = None,
    goal_target_center_x_norm: float = 0.5,
    bearing_cue: str = "auto",
    patch_similarities: Callable[[Image.Image, Image.Image], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Estimate a conservative bearing from the complete four-frame snapshot.

    Positive direction is the existing local-frame convention (left,
    positive y). Therefore a goal on the right side of the image returns
    -1. SIFT establishes geometric scale. If geometry is sparse, matching
    spatial DINO features can contribute bearing votes but never scale.
    """

    if bearing_cue not in {"auto", "feature_only"}:
        raise ValueError("bearing cue must be 'auto' or 'feature_only'")
    if (
        isinstance(goal_target_center_x_norm, bool)
        or not np.isfinite(float(goal_target_center_x_norm))
        or not 0.0 <= float(goal_target_center_x_norm) <= 1.0
    ):
        raise ValueError("goal target center x must be finite and in [0, 1]")
    target_center_x_norm = float(goal_target_center_x_norm)

    recent = tuple(observations)[-4:]
    if len(recent) < 4:
        return {
            "schema": "v70_visual_bearing_v2",
            "valid": False,
            "direction": 0,
            "reason": "need_four_recent_frames",
            "observed_frame_count": len(recent),
            "frames": [],
        }

    if observation_yaw_offsets_rad is None:
        yaw_offsets = (0.0,) * len(recent)
    else:
        yaw_offsets = tuple(float(value) for value in observation_yaw_offsets_rad)[-4:]
        if len(yaw_offsets) != len(recent) or not np.isfinite(yaw_offsets).all():
            raise ValueError("observation yaw offsets must match four finite frames")

    goal_roi = _normalized_goal_roi(goal_roi_norm)
    # This crop is auxiliary bearing evidence only. NoMaD/V70 continues to
    # receive the unmodified full-frame goal from the planning job.
    bearing_goal_image = (
        _crop_goal_roi(goal_image, goal_roi)
        if goal_roi is not None
        else goal_image
    )
    profile_evidence = {
        "cue": (
            "goal_roi_feature"
            if goal_roi is not None
            else "generic_feature"
        ),
        "goal_roi_norm": (
            list(goal_roi) if goal_roi is not None else None
        ),
        "goal_reference_area_fraction": (
            float((goal_roi[2] - goal_roi[0]) * (goal_roi[3] - goal_roi[1]))
            if goal_roi is not None
            else 1.0
        ),
        "goal_target_center_x_norm": target_center_x_norm,
    }

    goal_gray = _gray(bearing_goal_image)
    sift = cv2.SIFT_create(nfeatures=1200)
    goal_keypoints, goal_descriptors = sift.detectAndCompute(
        goal_gray,
        None,
    )
    # Padded history must not turn a single view into multiple independent votes.
    frames = []
    seen = set()
    for index in reversed(range(len(recent))):
        observation = recent[index]
        key = (observation.size, observation.mode, observation.tobytes())
        if key in seen:
            frame = {"frame_index": index, "valid": False, "direction": 0,
                     "reason": "duplicate_observation"}
        elif goal_descriptors is None or len(goal_keypoints) < 8:
            frame = {"frame_index": index, "valid": False, "direction": 0,
                     "reason": "goal_descriptors_missing"}
        else:
            frame = _one_frame(
                goal_gray, goal_keypoints, goal_descriptors, observation,
                frame_index=index, lateral_deadband=lateral_deadband,
            )
        seen.add(key)
        frames.append(frame)
    frames.reverse()
    # Only fill gaps in the latest pair. Never replace a geometric match,
    # including a centered match or conflicting observations.
    if (bearing_cue == "auto" and patch_similarities is not None
            and sum(bool(f["valid"]) for f in frames) < 2
            and all(f["reason"] != "duplicate_observation" for f in frames[-2:])):
        for f in frames[-2:]:
            if f["valid"]:
                continue
            observation = recent[f["frame_index"]]
            match = patch_bearing(
                patch_similarities(observation, bearing_goal_image), continuing=True
            )
            f["patch_reason"] = match["reason"]
            if match["valid"]:
                # Convert the two reflected pixel offsets back to the same
                # image coordinate system used by the homography estimator.
                offset = (match["direct"]["offset"] - match["mirror"]["offset"]) / 2
                f.update(valid=True, reason="reciprocal_patch_match",
                         projected_center_x_norm=0.5 + offset)
                profile_evidence["cue"] = "spatial_feature"
    for frame, yaw_offset in zip(frames, yaw_offsets):
        if frame.get("valid") and "projected_center_x_norm" in frame:
            bearing, corrected_center = _pose_corrected_bearing(
                float(frame["projected_center_x_norm"]),
                yaw_offset,
                target_center_x_norm,
            )
            angular_deadband = lateral_deadband * CAMERA_HORIZONTAL_FOV_RAD
            direction = 1 if bearing > angular_deadband else -1 if bearing < -angular_deadband else 0
            frame["raw_projected_center_x_norm"] = frame["projected_center_x_norm"]
            frame["projected_center_x_norm"] = corrected_center
            frame["bearing_rad"] = bearing
            frame["yaw_offset_rad"] = yaw_offset
            frame["direction"] = direction
            frame["direction_name"] = "left" if direction > 0 else "right" if direction < 0 else "center"
    if profile_evidence["cue"] == "spatial_feature":
        pair = frames[-2:]
        if not (pair[0]["direction"] in (-1, 1)
                and pair[0]["direction"] == pair[1]["direction"]):
            for frame in pair:
                if frame["reason"] == "reciprocal_patch_match":
                    frame.update(valid=False, direction=0, reason="unconfirmed_patch")
            profile_evidence["cue"] = "goal_roi_feature" if goal_roi else "generic_feature"
    valid_frames = [frame for frame in frames if frame.get("valid")]
    directions = [
        int(frame["direction"])
        for frame in valid_frames
        if int(frame["direction"]) in (-1, 1)
    ]
    counts = {
        direction: directions.count(direction)
        for direction in (-1, 1)
    }

    if not directions:
        if len(valid_frames) >= 3:
            return {
                "schema": "v70_visual_bearing_v2",
                "valid": True,
                "direction": 0,
                "direction_name": "center",
                "center_x_norm": 0.5,
                "consensus_count": len(valid_frames),
                "valid_frame_count": len(valid_frames),
                "observed_frame_count": len(recent),
                "frames": frames,
                "reason": "four_frame_center_consensus",
                **profile_evidence,
            }
        return {
            "schema": "v70_visual_bearing_v2",
            "valid": False,
            "direction": 0,
            "reason": "not_enough_valid_frames",
            "valid_frame_count": len(valid_frames),
            "observed_frame_count": len(recent),
            "frames": frames,
            **profile_evidence,
        }

    direction, consensus_count = max(
        counts.items(),
        key=lambda item: item[1],
    )
    opposing_count = counts[-direction]
    if opposing_count > 0 or consensus_count < 2:
        # Mixed lateral votes are common during an active scan.  Treat the
        # frame set as an unlatched/center observation instead of invalidating
        # the whole plan and requesting another full scan.  Physical safety
        # filtering remains downstream; this only prevents one contradictory
        # feature match from creating a scan-only loop.
        all_centers = [
            float(frame.get("projected_center_x_norm", 0.5))
            for frame in valid_frames
            if "projected_center_x_norm" in frame
        ]
        return {
            "schema": "v70_visual_bearing_v2",
            "valid": True,
            "direction": 0,
            "direction_name": "center",
            "center_x_norm": (
                float(np.median(all_centers)) if all_centers else 0.5
            ),
            "consensus_count": consensus_count,
            "opposing_count": opposing_count,
            "valid_frame_count": len(valid_frames),
            "observed_frame_count": len(recent),
            "frames": frames,
            "reason": (
                "frame_direction_disagreement"
                if opposing_count > 0
                else "insufficient_lateral_consensus"
            ),
            **profile_evidence,
        }

    consensus_frames = [
        frame
        for frame in valid_frames
        if int(frame["direction"]) == direction
    ]
    centers = [
        float(frame["projected_center_x_norm"])
        for frame in consensus_frames
        if "projected_center_x_norm" in frame
    ]
    return {
        "schema": "v70_visual_bearing_v2",
        "valid": True,
        "direction": direction,
        "direction_name": (
            "right" if direction < 0
            else "left"
        ),
        "center_x_norm": (
            float(np.median(centers)) if centers else None
        ),
        "consensus_count": consensus_count,
        "opposing_count": opposing_count,
        "valid_frame_count": len(valid_frames),
        "observed_frame_count": len(recent),
        "frames": frames,
        "bearing_rad": confirmed_bearing(frames, direction),
        "reason": "reliable_lateral_frame_no_opposition",
        **profile_evidence,
    }


def unresolved_frame_direction_conflict(
    visual_bearing: dict[str, Any],
) -> tuple[bool, set[int]]:
    """Return whether any opposing valid lateral votes remain unresolved."""

    directions = {
        int(frame.get("direction", 0))
        for frame in visual_bearing.get("frames", [])
        if isinstance(frame, dict)
        and frame.get("valid")
        and int(frame.get("direction", 0)) in (-1, 1)
    }
    trusted_direction = (
        bool(visual_bearing.get("valid"))
        and int(visual_bearing.get("direction", 0)) in (-1, 1)
        and int(visual_bearing.get("consensus_count", 0)) >= 1
        and int(visual_bearing.get("opposing_count", 0)) == 0
    )
    return len(directions) > 1 and not trusted_direction, directions


__all__ = [
    "distinct_matches",
    "patch_bearing",
    "estimate_goal_visual_bearing",
    "unresolved_frame_direction_conflict",
]

