"""Mesh-field dependency graph builder for streamline_v2.

This builder stays entirely in the estimated-mesh field:

* current pose: ``obj.any6d_original_pose``
* goal pose: reconstructed from ``obj.v2_position`` and ``obj.v2_rotation``
* geometry: ``obj.any6d_scaled_mesh`` vertices plus face centroids

It intentionally does not use ``pose_after_physics``, ``real_pt_transform``,
``v2_real_pt_transform``, ``complete_voxels``, or ``real_voxels``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from organize_it.modules.dependency_teleport_planner_v2 import (
    DependencyGraphConfig,
    _aabb,
    _apply,
    _as4,
    _norm_pairs,
    _object_color,
    _world_to_pixel,
    _xy_keys,
)
from organize_it.modules.object_id_utils import is_table_object_id


@dataclass
class MeshObjState:
    obj_id: str
    points_local: np.ndarray = field(repr=False)
    current_pose: np.ndarray
    goal_pose: np.ndarray
    current_points: np.ndarray = field(repr=False)
    goal_points: np.ndarray = field(repr=False)
    current_aabb: Tuple[float, float, float, float, float, float]
    goal_aabb: Tuple[float, float, float, float, float, float]
    current_xykeys: np.ndarray = field(repr=False)
    goal_xykeys: np.ndarray = field(repr=False)
    dep_depart: Set[str] = field(default_factory=set)
    dep_goal_support: Set[str] = field(default_factory=set)
    dep_goal_occupy: Set[str] = field(default_factory=set)


def mesh_points_local(obj: Any, obj_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{obj_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float64)
    faces = np.asarray(mesh.get("faces"), dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or vertices.shape[0] == 0:
        raise ValueError(f"{obj_id}: any6d_scaled_mesh.vertices must be non-empty Nx3")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError(f"{obj_id}: any6d_scaled_mesh.faces must be non-empty Mx3")
    return np.vstack([vertices[:, :3], vertices[faces].mean(axis=1)])


def canonical_bbox_center_local(obj: Any, obj_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{obj_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or vertices.shape[0] == 0:
        raise ValueError(f"{obj_id}: any6d_scaled_mesh.vertices must be non-empty Nx3")
    return (vertices[:, :3].min(axis=0) + vertices[:, :3].max(axis=0)) * 0.5


def goal_pose_from_v2_dof(obj: Any, obj_id: str) -> np.ndarray:
    position = np.asarray(getattr(obj, "v2_position", None), dtype=np.float64)
    rotation = np.asarray(getattr(obj, "v2_rotation", None), dtype=np.float64)
    if position.shape != (3,):
        raise ValueError(f"{obj_id}: v2_position must be shape (3,), got {position.shape}")
    if rotation.shape != (3, 3):
        raise ValueError(f"{obj_id}: v2_rotation must be shape (3,3), got {rotation.shape}")
    local_center = canonical_bbox_center_local(obj, obj_id)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = position - rotation @ local_center
    return pose


def build_states(
    scene: Any,
    *,
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    current_transforms: Optional[Dict[str, Any]] = None,
    cfg: Optional[DependencyGraphConfig] = None,
) -> Dict[str, MeshObjState]:
    cfg = cfg or DependencyGraphConfig()
    cur_pairs = _norm_pairs(current_support)
    goal_pairs = _norm_pairs(goal_support)
    current_transforms = current_transforms or {}

    states: Dict[str, MeshObjState] = {}
    for obj_id_raw, obj in scene.objects.items():
        obj_id = str(obj_id_raw)
        if is_table_object_id(obj_id):
            continue
        if getattr(obj, "mask", None) is None:
            continue

        points_local = mesh_points_local(obj, obj_id)
        original_pose = _as4(f"{obj_id}.any6d_original_pose", getattr(obj, "any6d_original_pose", None))
        current_delta = _as4(
            f"current_transforms[{obj_id}]",
            current_transforms.get(obj_id, np.eye(4, dtype=np.float64)),
        )
        current_pose = current_delta @ original_pose
        goal_pose = goal_pose_from_v2_dof(obj, obj_id)
        current_points = _apply(current_pose, points_local)
        goal_points = _apply(goal_pose, points_local)
        states[obj_id] = MeshObjState(
            obj_id=obj_id,
            points_local=points_local,
            current_pose=current_pose,
            goal_pose=goal_pose,
            current_points=current_points,
            goal_points=goal_points,
            current_aabb=_aabb(current_points),
            goal_aabb=_aabb(goal_points),
            current_xykeys=_xy_keys(current_points, cfg.footprint_cell),
            goal_xykeys=_xy_keys(goal_points, cfg.footprint_cell),
        )

    current_children: Dict[str, Set[str]] = {}
    for upper, lower in cur_pairs:
        current_children.setdefault(lower, set()).add(upper)
    for obj_id, st in states.items():
        st.dep_depart = {upper for upper in current_children.get(obj_id, set()) if upper in states}
    for upper, lower in goal_pairs:
        if upper in states and lower in states:
            states[upper].dep_goal_support.add(lower)
    return states


def _pose_delta(scene: Any, obj_id: str, target_pose: np.ndarray) -> np.ndarray:
    original_pose = _as4(f"{obj_id}.any6d_original_pose", scene.objects[obj_id].any6d_original_pose)
    return np.asarray(target_pose, dtype=np.float64) @ np.linalg.inv(original_pose)


def _draw_state_topdown(
    scene: Any,
    *,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List],
    goal_support: Optional[List],
    current_transforms: Dict[str, np.ndarray],
    out_path: Path,
    title: str,
    moved_obj_id: Optional[str] = None,
    graph_cfg: Optional[DependencyGraphConfig] = None,
    image_size: int = 1200,
) -> None:
    margin = 70
    canvas = np.full((image_size, image_size, 3), 255, dtype=np.uint8)
    xmin, xmax, ymin, ymax = table_bounds
    table_px = _world_to_pixel(
        np.array([[xmin, ymin], [xmax, ymax]], dtype=np.float64),
        table_bounds,
        image_size,
        margin,
    )
    cv2.rectangle(canvas, tuple(table_px[0]), tuple(table_px[1]), (210, 210, 210), thickness=2)

    states = build_states(
        scene,
        current_support=current_support,
        goal_support=goal_support,
        current_transforms=current_transforms,
        cfg=graph_cfg,
    )
    for obj_id in sorted(states):
        st = states[obj_id]
        pts = _world_to_pixel(st.current_points[:, :2], table_bounds, image_size, margin)
        color = _object_color(obj_id)
        overlay = canvas.copy()
        for x, y in pts:
            if 0 <= x < image_size and 0 <= y < image_size:
                cv2.circle(overlay, (int(x), int(y)), 2, color, thickness=-1, lineType=cv2.LINE_AA)
        canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0)

    for obj_id in sorted(states):
        st = states[obj_id]
        center = st.current_points[:, :2].mean(axis=0, keepdims=True)
        x, y = _world_to_pixel(center, table_bounds, image_size, margin)[0]
        color = _object_color(obj_id)
        radius = 8 if obj_id == moved_obj_id else 5
        cv2.circle(canvas, (int(x), int(y)), radius, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (int(x), int(y)), max(2, radius - 3), color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            obj_id,
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            obj_id,
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(canvas, title, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def write_debug_dep_plan(
    scene: Any,
    *,
    plan_steps: List[Dict[str, Any]],
    out_dir: Path,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    graph_cfg: Optional[DependencyGraphConfig] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("step_*.png"):
        old.unlink()
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        summary_path.unlink()

    current_transforms: Dict[str, np.ndarray] = {}
    _draw_state_topdown(
        scene,
        table_bounds=table_bounds,
        current_support=current_support,
        goal_support=goal_support,
        current_transforms=current_transforms,
        out_path=out_dir / "step_000_initial.png",
        title="step 000 | initial | mesh v3",
        graph_cfg=graph_cfg,
    )

    for idx, step in enumerate(plan_steps, start=1):
        obj_id = str(step["obj_id"])
        target_pose = _as4(f"plan_steps[{idx}].target_world_pose", step["target_world_pose"])
        current_transforms[obj_id] = _pose_delta(scene, obj_id, target_pose)
        label = f"step {idx:03d} | {step.get('kind', 'move')} | {obj_id}"
        if step.get("kind") == "buffer" and step.get("reserve_goal_of"):
            label += f" | reserve {step['reserve_goal_of']}"
        _draw_state_topdown(
            scene,
            table_bounds=table_bounds,
            current_support=current_support,
            goal_support=goal_support,
            current_transforms=current_transforms,
            out_path=out_dir / f"step_{idx:03d}_{step.get('kind', 'move')}_{obj_id}.png",
            title=label,
            moved_obj_id=obj_id,
            graph_cfg=graph_cfg,
        )

    summary = {
        "version": "planner_v3_mesh_field",
        "n_steps": len(plan_steps),
        "images": sorted(p.name for p in out_dir.glob("step_*.png")),
        "plan_steps": [
            {
                "obj_id": step.get("obj_id"),
                "kind": step.get("kind"),
                "reserve_goal_of": step.get("reserve_goal_of"),
            }
            for step in plan_steps
        ],
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
