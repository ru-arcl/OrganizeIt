"""Real partial point-cloud transform helpers for streamline v2."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from organize_it.modules.axis_convention import DslAxisConvention, convention_from_folder
from organize_it.modules.masked_depth_pointcloud import robust_inlier_points, robust_points_bbox
from organize_it.modules.utils import TA_Real_Scene

from .layout_dof_filling import (
    _compute_filled_layout_pose_overrides,
)


def _real_voxel_points(scene: TA_Real_Scene, object_id: str) -> np.ndarray:
    obj = scene.objects[object_id]
    pts = np.asarray(getattr(obj, "real_voxels", None), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"{object_id}: real_voxels must be non-empty Nx3, got {pts.shape}")
    return pts


def _transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float32)], axis=1)
    return (pts_h @ np.asarray(T, dtype=np.float32).T)[:, :3].astype(np.float32)


def _translation_transform(delta_xyz: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = np.asarray(delta_xyz, dtype=np.float32).reshape(3)
    return T


def _yaw_about_point_transform(center: np.ndarray, yaw_rad: float) -> np.ndarray:
    c = float(math.cos(yaw_rad))
    s = float(math.sin(yaw_rad))
    R = np.eye(4, dtype=np.float32)
    R[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    to_origin = _translation_transform(-np.asarray(center, dtype=np.float32).reshape(3))
    back = _translation_transform(np.asarray(center, dtype=np.float32).reshape(3))
    return back @ R @ to_origin


def _wrap_pi(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _undirected_angle_delta(target: float, current: float) -> float:
    delta = _wrap_pi(target - current)
    if delta > math.pi * 0.5:
        delta -= math.pi
    elif delta <= -math.pi * 0.5:
        delta += math.pi
    return float(delta)


PCA_ALIGN_MIN_XY_BBOX_RATIO = 1.5


def _points_long_axis_angle_xy(points: np.ndarray) -> float:
    xy = robust_inlier_points(points)[:, :2]
    if xy.shape[0] < 3:
        raise ValueError("need at least 3 points to estimate long axis")
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    values, vectors = np.linalg.eigh(cov.astype(np.float64))
    axis = vectors[:, int(np.argmax(values))]
    return float(math.atan2(float(axis[1]), float(axis[0])))


def _oriented_xy_bbox_ratio(points: np.ndarray) -> float:
    xy = robust_inlier_points(points)[:, :2].astype(np.float32)
    if xy.shape[0] < 3:
        raise ValueError("need at least 3 points to estimate oriented xy bbox")
    (_center, size, _angle) = cv2.minAreaRect(xy)
    size = np.asarray(size, dtype=np.float32)
    short = max(float(np.min(size)), 1e-6)
    return float(np.max(size) / short)


def _apply_world_adjust(
    states: dict[str, dict[str, np.ndarray]],
    object_id: str,
    T_adjust: np.ndarray,
) -> None:
    states[object_id]["T_delta"] = np.asarray(T_adjust, dtype=np.float32) @ states[object_id]["T_delta"]
    states[object_id]["points"] = _transform_points(states[object_id]["points"], T_adjust)


def _align_partial_cloud_axes(
    states: dict[str, dict[str, np.ndarray]],
    constraints: list[dict[str, object]],
) -> list[dict[str, object]]:
    adjustments: list[dict[str, object]] = []
    for relation in constraints:
        if not isinstance(relation, dict) or relation.get("type") != "align_axis":
            continue
        axis = str(relation.get("axis"))
        if axis not in {"horizontal", "vertical"}:
            continue
        object_id = str(relation["object"])
        if object_id not in states:
            raise ValueError(f"align_axis references unknown object: {object_id!r}")
        bbox = robust_points_bbox(states[object_id]["points"])
        xy_ratio = _oriented_xy_bbox_ratio(states[object_id]["points"])
        if xy_ratio <= PCA_ALIGN_MIN_XY_BBOX_RATIO:
            continue
        # align_axis is UNDIRECTED: it brings a long edge onto an axis, not onto a
        # direction. A 180 deg about-z frame change maps each axis onto itself, so
        # the DSL target angle and the world-measured angle agree modulo pi and no
        # domain conversion is required here (see _undirected_angle_delta).
        target = 0.0 if axis == "horizontal" else math.pi * 0.5
        current = _points_long_axis_angle_xy(states[object_id]["points"])
        yaw = _undirected_angle_delta(target, current)
        if abs(yaw) <= 1e-6:
            continue
        center = bbox["center"]
        T_adjust = _yaw_about_point_transform(center, yaw)
        _apply_world_adjust(states, object_id, T_adjust)
        adjustments.append(
            {
                "type": "align_axis",
                "object": object_id,
                "axis": axis,
                "yaw_delta_deg": float(math.degrees(yaw)),
                "before_axis_deg": float(math.degrees(current)),
            }
        )
    return adjustments


def _bbox_axis_center(points: np.ndarray, axis: str) -> float:
    idx = 0 if axis == "x" else 1
    return float(robust_points_bbox(points)["center"][idx])


def _bbox_axis_size(points: np.ndarray, axis: str) -> float:
    idx = 0 if axis == "x" else 1
    bbox = robust_points_bbox(points)
    return float(bbox["max"][idx] - bbox["min"][idx])


def _translate_state_axis(
    states: dict[str, dict[str, np.ndarray]],
    object_id: str,
    axis: str,
    delta: float,
) -> None:
    delta_xyz = np.zeros(3, dtype=np.float32)
    delta_xyz[0 if axis == "x" else 1] = float(delta)
    _apply_world_adjust(states, object_id, _translation_transform(delta_xyz))


def _bbox_axis_center_dsl(points: np.ndarray, axis: str, convention: DslAxisConvention) -> float:
    """DOMAIN BOUNDARY (world -> DSL): read a real cloud's axis centre into the DSL domain.

    The partial clouds live in the world frame; the constraints being applied are
    DSL-domain, so every centre read for DSL reasoning crosses here.
    """
    return convention.world_to_dsl_scalar(_bbox_axis_center(points, axis), axis)


def _translate_state_axis_from_dsl(
    states: dict[str, dict[str, np.ndarray]],
    object_id: str,
    axis: str,
    dsl_delta: float,
    convention: DslAxisConvention,
) -> float:
    """DOMAIN BOUNDARY (DSL -> world): apply a DSL-domain displacement to a world cloud.

    Returns the world-frame delta actually applied.
    """
    world_delta = convention.dsl_to_world_scalar(dsl_delta, axis)
    _translate_state_axis(states, object_id, axis, world_delta)
    return world_delta


def _real_pt_goal_states_from_dsl(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
    constraints: list[dict[str, object]],
    apply_refine: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Per-object goal state of the real partial cloud: T_delta and the moved points.

    ``T_delta`` = layout goal pose composed with the object's inverse current pose,
    then the PCA yaw that squares the partial cloud to horizontal/vertical (the only
    real_pt-specific alignment; the mesh keeps its perception yaw). ``apply_refine``
    additionally runs the real_pt layout refine -- Step J's collision fix, which the
    Step I force-relaxation now subsumes, so Step I calls this with ``apply_refine=False``
    to get base + PCA and lets its own solver handle the layout.
    """
    final_poses, _pose_debug, _on_top_adjustments = _compute_filled_layout_pose_overrides(
        scene, folder, filled
    )
    states: dict[str, dict[str, np.ndarray]] = {}
    for object_id, final_pose in final_poses.items():
        current_pose = np.asarray(
            getattr(scene.objects[object_id], "any6d_original_pose", None), dtype=np.float32
        )
        if current_pose.shape != (4, 4):
            raise ValueError(f"{object_id}: any6d_original_pose must be 4x4, got {current_pose.shape}")
        T_delta = np.asarray(final_pose, dtype=np.float32) @ np.linalg.inv(current_pose).astype(np.float32)
        states[object_id] = {
            "T_delta": T_delta.astype(np.float32),
            "points": _transform_points(_real_voxel_points(scene, object_id), T_delta),
        }
    # The constraints are DSL-domain while the clouds are world-frame, so the
    # relation appliers below carry the convention across that boundary.
    convention = convention_from_folder(folder)
    _align_partial_cloud_axes(states, constraints)
    if apply_refine:
        _refine_partial_cloud_layout(states, constraints, convention)
    return states


def _refine_partial_cloud_layout(
    states: dict[str, dict[str, np.ndarray]],
    constraints: list[dict[str, object]],
    convention: DslAxisConvention,
) -> list[dict[str, object]]:
    """Apply the DSL layout relations to the real partial clouds.

    The clouds are world-frame; ``constraints`` are DSL-domain. Every centre is
    therefore read INTO the DSL domain, all reasoning happens there, and each
    resulting displacement is taken BACK to the world frame to move the cloud.
    ``delta`` is recorded in world units (what was actually applied).
    """
    adjustments: list[dict[str, object]] = []
    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = relation.get("type")
        if kind == "in_same_vertical_line":
            # DSL domain: share the DSL x coordinate.
            axis = "x"
            anchor = str(relation["anchor"])
            target = _bbox_axis_center_dsl(states[anchor]["points"], axis, convention)
            for object_id in map(str, relation["objects"]):
                if object_id == anchor:
                    continue
                dsl_delta = target - _bbox_axis_center_dsl(states[object_id]["points"], axis, convention)
                delta = _translate_state_axis_from_dsl(states, object_id, axis, dsl_delta, convention)
                adjustments.append(
                    {"type": kind, "object": object_id, "anchor": anchor, "axis": axis, "delta": float(delta)}
                )
        elif kind == "in_same_horizontal_line":
            # DSL domain: share the DSL y coordinate.
            axis = "y"
            anchor = str(relation["anchor"])
            target = _bbox_axis_center_dsl(states[anchor]["points"], axis, convention)
            for object_id in map(str, relation["objects"]):
                if object_id == anchor:
                    continue
                dsl_delta = target - _bbox_axis_center_dsl(states[object_id]["points"], axis, convention)
                delta = _translate_state_axis_from_dsl(states, object_id, axis, dsl_delta, convention)
                adjustments.append(
                    {"type": kind, "object": object_id, "anchor": anchor, "axis": axis, "delta": float(delta)}
                )
        elif kind == "evenly_spaced_from_anchor":
            # DSL domain: `order` runs along the DSL axis, so the whole sequence is
            # laid out in DSL coordinates around the anchor's DSL centre. Extents
            # are magnitudes and are frame-invariant.
            axis = str(relation["axis"])
            if axis not in {"x", "y"}:
                raise ValueError(f"evenly_spaced_from_anchor.axis must be x or y, got {axis!r}")
            order = [str(value) for value in relation["order"]]
            anchor = str(relation["anchor"])
            spacing = float(relation["spacing"])
            anchor_index = order.index(anchor)
            centers = {
                object_id: _bbox_axis_center_dsl(states[object_id]["points"], axis, convention)
                for object_id in order
            }
            sizes = {object_id: _bbox_axis_size(states[object_id]["points"], axis) for object_id in order}
            desired: dict[str, float] = {anchor: centers[anchor]}

            def step(a: str, b: str) -> float:
                if str(relation.get("mode")) == "obj_center":
                    return spacing
                return spacing + 0.5 * sizes[a] + 0.5 * sizes[b]

            for i in range(anchor_index + 1, len(order)):
                desired[order[i]] = desired[order[i - 1]] + step(order[i - 1], order[i])
            for i in range(anchor_index - 1, -1, -1):
                desired[order[i]] = desired[order[i + 1]] - step(order[i], order[i + 1])
            for object_id in order:
                if object_id == anchor:
                    continue
                dsl_delta = desired[object_id] - _bbox_axis_center_dsl(
                    states[object_id]["points"], axis, convention
                )
                delta = _translate_state_axis_from_dsl(states, object_id, axis, dsl_delta, convention)
                adjustments.append(
                    {
                        "type": kind,
                        "object": object_id,
                        "anchor": anchor,
                        "axis": axis,
                        "delta": float(delta),
                        "target_center_dsl": float(desired[object_id]),
                    }
                )
    return adjustments
