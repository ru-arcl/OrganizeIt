"""Metric DSL filling and layout refinement helpers for streamline v2."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from organize_it.modules.axis_convention import SIM_CONVENTION, DslAxisConvention, convention_from_folder
from organize_it.modules.goal_depth_matching import _build_K_from_camera_info, _scale_intrinsics
from organize_it.modules.layout_dsl import DSL_NAME, compute_layout_poses
from organize_it.modules.dependency_teleport_planner_v2 import DependencyGraphConfig
from organize_it.modules.masked_depth_pointcloud import (
    DEFAULT_DECLIP_BIN_M,
    DEFAULT_DECLIP_FRAC,
    DEFAULT_DECLIP_GAP_BINS,
    backproject_world,
    masked_world_points,
)
from organize_it.modules.nvdiffrast_scene_renderer import render_scene
from organize_it.modules.utils import TA_Real_Object, TA_Real_Scene

from .artifacts import (
    FILLED_LAYOUT_POSES_NAME,
    FILLED_LAYOUT_RENDER_NAME,
    LAYOUT_REFINE_SUMMARY_NAME,
    OPTIMIZED_RELATIONAL_DSL_NAME,
    OPTIMIZED_TOPDOWN_NAME,
    _dof_filling_dir,
    _layout_opt_dir,
    _layout_preview_object_ids,
    _load_json,
    _load_table_size_m,
    _raw_filled_layout_path,
    _refined_layout_path,
    _scene_image_shape,
    _write_json,
)
from .footprint_occupancy import points_in_xy_footprint
from .unified_layout_optimization import (
    Field as UnifiedField,
    rigid_groups_from_relations,
    validate_layout,
)


OFFSET_ZERO_EPS = 0.011
ON_TOP_CLEARANCE_M = 0.002
LAYOUT_REFINE_MAX_ITERS = 10
GOAL_BLOCK_REFINE_CLEARANCE_M = 0.003
TABLE_BOUNDARY_MARGIN_M = 0.03
GOAL_BLOCK_Z_RANGE_M = 0.10


def _layout_objects_have_matrix(scene: TA_Real_Scene, folder: Path, attr: str) -> bool:
    for object_id in _layout_preview_object_ids(folder, scene):
        if object_id not in scene.objects:
            return False
        value = getattr(scene.objects[object_id], attr, None)
        if value is None or np.asarray(value).shape != (4, 4):
            return False
    return True


def _layout_objects_have_v2_dof(scene: TA_Real_Scene, folder: Path) -> bool:
    for object_id in _layout_preview_object_ids(folder, scene):
        if object_id not in scene.objects:
            return False
        obj = scene.objects[object_id]
        position = getattr(obj, "v2_position", None)
        rotation = getattr(obj, "v2_rotation", None)
        if position is None or np.asarray(position).shape != (3,):
            return False
        if rotation is None or np.asarray(rotation).shape != (3, 3):
            return False
    return True


def _object_local_center(obj: TA_Real_Object, object_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{object_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"{object_id}: invalid any6d_scaled_mesh.vertices shape={vertices.shape}")
    return ((vertices.min(axis=0) + vertices.max(axis=0)) * 0.5).astype(np.float32)


def _world_center_from_pose(pose_world_from_local: np.ndarray, local_center: np.ndarray) -> np.ndarray:
    center_h = np.concatenate([local_center.astype(np.float32), np.array([1.0], dtype=np.float32)])
    return (pose_world_from_local @ center_h)[:3].astype(np.float32)


def _goal_mask_key_and_area(obj: TA_Real_Object) -> tuple[str, int]:
    raw_id = getattr(obj, "raw_goal_mask_id", None)
    mask = np.asarray(getattr(obj, "goal_mask", None)).astype(bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError(f"{getattr(obj, 'obj_id', '<object>')}: invalid goal_mask")
    if raw_id is not None:
        return f"raw:{int(raw_id)}", int(mask.sum())
    mask_digest = hashlib.sha1(np.packbits(mask.reshape(-1)).tobytes()).hexdigest()
    return f"mask:{mask.shape}:{int(mask.sum())}:{mask_digest}", int(mask.sum())


def _goal_pointcloud_context(scene: TA_Real_Scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    goal_depth_mm = np.asarray(getattr(scene, "goal_estimate_depth", None), dtype=np.float32)
    if goal_depth_mm.ndim != 2:
        raise ValueError(f"scene.goal_estimate_depth must be HxW, got {goal_depth_mm.shape}")
    if not scene.camera_info:
        raise ValueError("scene.camera_info is required")
    K = _scale_intrinsics(
        _build_K_from_camera_info(scene.camera_info),
        _scene_image_shape(scene),
        goal_depth_mm.shape,
    )
    ext = scene.camera_info.get("extrinsics")
    if ext is None or "T_world_from_cam" not in ext:
        raise ValueError("scene.camera_info.extrinsics.T_world_from_cam required")
    T_world_from_cam = np.asarray(ext["T_world_from_cam"], dtype=np.float32)
    if T_world_from_cam.shape != (4, 4):
        raise ValueError(f"T_world_from_cam must be 4x4, got {T_world_from_cam.shape}")
    return backproject_world(goal_depth_mm, K, T_world_from_cam)


def _goal_footprint_stats(scene: TA_Real_Scene, object_ids: list[str]) -> dict[str, dict[str, object]]:
    pts_world, valid, depth_m = _goal_pointcloud_context(scene)
    stats: dict[str, dict[str, object]] = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        mask = np.asarray(getattr(obj, "goal_mask", None)).astype(bool)
        if mask.shape != depth_m.shape or not mask.any():
            raise ValueError(f"{object_id}: invalid goal_mask shape={mask.shape}, expected {depth_m.shape}")
        res = masked_world_points(
            pts_world,
            valid,
            depth_m,
            mask,
            declip=True,
            bin_m=DEFAULT_DECLIP_BIN_M,
            frac=DEFAULT_DECLIP_FRAC,
            gap_bins=DEFAULT_DECLIP_GAP_BINS,
        )
        if res is None:
            raise RuntimeError(f"{object_id}: goal mask has no valid depth pixels")
        pts, valid_pixels, kept_pixels = res
        xy_min = pts[:, :2].min(axis=0)
        xy_max = pts[:, :2].max(axis=0)
        key, mask_area = _goal_mask_key_and_area(obj)
        stats[object_id] = {
            "center_xy": ((xy_min + xy_max) * 0.5).astype(np.float32),
            "range_x": (float(xy_min[0]), float(xy_max[0])),
            "range_y": (float(xy_min[1]), float(xy_max[1])),
            "entity_key": key,
            "mask_area": mask_area,
            "valid_depth_pixels": int(valid_pixels),
            "kept_depth_pixels": int(kept_pixels),
        }
    return stats


def _goal_footprint_stats_in_dsl(
    scene: TA_Real_Scene,
    object_ids: list[str],
    convention: DslAxisConvention,
) -> dict[str, dict[str, object]]:
    """:func:`_goal_footprint_stats`, with every measured value moved INTO the DSL domain.

    The goal footprints are back-projected in the world frame. The DSL is its own
    coordinate domain, so this is the boundary where perception crosses in: each
    footprint centre and each axis range is converted here, once. Every relation
    filled downstream then composes purely in DSL coordinates -- including offsets,
    which subtract two already-converted centres rather than flipping a world delta.

    A range flips end-for-end on a negated axis, so it is re-ordered to stay
    ``(min, max)``.
    """
    stats = _goal_footprint_stats(scene, object_ids)
    for row in stats.values():
        row["center_xy"] = convention.world_to_dsl_point(row["center_xy"])[:2].astype(np.float32)
        for axis in ("x", "y"):
            low, high = row[f"range_{axis}"]
            a = convention.world_to_dsl_scalar(float(low), axis)
            b = convention.world_to_dsl_scalar(float(high), axis)
            row[f"range_{axis}"] = (min(a, b), max(a, b))
    return stats


def _find(parent: dict[str, str], value: str) -> str:
    while parent[value] != value:
        parent[value] = parent[parent[value]]
        value = parent[value]
    return value


def _goal_centers_with_overlap_groups(
    stats: dict[str, dict[str, object]],
    constraints: list[dict[str, object]],
) -> dict[str, np.ndarray]:
    parent = {object_id: object_id for object_id in stats}
    for relation in constraints:
        if relation.get("type") != "xy_offset_from":
            continue
        obj = str(relation["object"])
        anchor = str(relation["anchor"])
        if obj not in parent or anchor not in parent:
            continue
        if abs(float(relation["dx"])) > OFFSET_ZERO_EPS or abs(float(relation["dy"])) > OFFSET_ZERO_EPS:
            continue
        ra = _find(parent, obj)
        rb = _find(parent, anchor)
        if ra != rb:
            parent[ra] = rb

    groups: dict[str, list[str]] = {}
    for object_id in stats:
        groups.setdefault(_find(parent, object_id), []).append(object_id)

    centers: dict[str, np.ndarray] = {}
    for object_ids in groups.values():
        source = max(object_ids, key=lambda object_id: int(stats[object_id]["mask_area"]))
        center = np.asarray(stats[source]["center_xy"], dtype=np.float32)
        for object_id in object_ids:
            centers[object_id] = center
    return centers


def _filled_offset(
    original: object,
    measured: float,
    *,
    shared_goal_mask: bool,
    table_axis_size_m: float,
) -> float:
    value = float(original)
    if shared_goal_mask:
        # Authored-DSL value: the VLM wrote this normalized offset in the DSL
        # domain and the two objects share one goal mask, so there is nothing to
        # measure. It is already DSL-native -- scale to metres, do not convert.
        return value * float(table_axis_size_m) * 0.5
    if abs(value) <= OFFSET_ZERO_EPS:
        return 0.0
    # `measured` is the difference of two DSL-domain centres (see the caller).
    return float(measured)


def _goal_axis_ranges_by_entity(
    stats: dict[str, dict[str, object]],
    object_ids: list[str],
    axis: str,
) -> list[tuple[float, float, str]]:
    if axis not in {"x", "y"}:
        raise ValueError(f"axis must be x or y, got {axis!r}")
    seen: set[str] = set()
    ranges: list[tuple[float, float, str]] = []
    for object_id in object_ids:
        row = stats[object_id]
        key = str(row["entity_key"])
        if key in seen:
            continue
        seen.add(key)
        ranges.append((*row[f"range_{axis}"], object_id))
    if not ranges:
        raise RuntimeError("evenly_spaced relation has no goal mask entities")
    return sorted(ranges, key=lambda item: item[0])


def _fill_even_spacing(stats: dict[str, dict[str, object]], relation: dict) -> float:
    object_ids = [str(value) for value in relation.get("objects", [])]
    if len(object_ids) < 2:
        raise ValueError("evenly_spaced_from_anchor.objects must contain at least two objects")
    ranges = _goal_axis_ranges_by_entity(stats, object_ids, str(relation.get("axis")))
    if len(ranges) == 1:
        return 0.01
    gaps = [max(0.0, ranges[i + 1][0] - ranges[i][1]) for i in range(len(ranges) - 1)]
    return float(min(gaps))


def _fill_layout_dsl_from_render_fix(scene: TA_Real_Scene, folder: Path) -> dict:
    dsl = _load_json(Path(folder) / DSL_NAME)
    filled = json.loads(json.dumps(dsl))
    constraints = filled.get("constraints")
    if not isinstance(constraints, list):
        raise ValueError(f"{DSL_NAME} must contain constraints list")
    object_ids = _layout_preview_object_ids(folder, scene)
    # ---- DOMAIN BOUNDARY: perception (world) -> DSL ------------------------
    # The DSL is its own coordinate domain. Every measured footprint crosses into
    # it here, once; from this line on, `stats` / `centers` are DSL coordinates
    # and every relation below composes purely in the DSL domain -- an offset
    # subtracts two already-converted centres, it never flips a world delta.
    convention = convention_from_folder(folder)
    stats = _goal_footprint_stats_in_dsl(scene, object_ids, convention)
    centers = _goal_centers_with_overlap_groups(stats, constraints)
    table_length_m, table_width_m = _load_table_size_m(folder)
    debug: list[dict] = []
    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = relation.get("type")
        if kind == "table_x":
            # DSL domain: absolute position = the DSL-domain footprint centre.
            obj = str(relation["object"])
            relation["x"] = float(centers[obj][0])
            debug.append({"type": kind, "object": obj, "x": relation["x"], "source": "goal_rgbd_footprint"})
        elif kind == "table_y":
            # DSL domain: absolute position = the DSL-domain footprint centre.
            obj = str(relation["object"])
            relation["y"] = float(centers[obj][1])
            debug.append({"type": kind, "object": obj, "y": relation["y"], "source": "goal_rgbd_footprint"})
        elif kind == "table_xy":
            # DSL domain: absolute position = the DSL-domain footprint centre.
            obj = str(relation["object"])
            center_xy = centers[obj]
            relation["x"] = float(center_xy[0])
            relation["y"] = float(center_xy[1])
            debug.append(
                {
                    "type": kind,
                    "object": obj,
                    "x": relation["x"],
                    "y": relation["y"],
                    "source": "goal_rgbd_footprint",
                }
            )
        elif kind == "x_offset_from":
            # DSL domain: BOTH endpoints already crossed the boundary, so the
            # offset is the difference of two DSL-domain centres.
            obj = str(relation["object"])
            anchor = str(relation["anchor"])
            shared_goal_mask = stats[obj]["entity_key"] == stats[anchor]["entity_key"]
            measured = float(centers[obj][0] - centers[anchor][0])
            relation["dx"] = _filled_offset(
                relation["dx"],
                measured,
                shared_goal_mask=shared_goal_mask,
                table_axis_size_m=table_length_m,
            )
            debug.append(
                {
                    "type": kind,
                    "object": obj,
                    "anchor": anchor,
                    "dx": relation["dx"],
                    "source": "vlm_normalized_shared_goal_mask"
                    if shared_goal_mask
                    else "goal_rgbd_footprint",
                }
            )
        elif kind == "y_offset_from":
            # DSL domain: BOTH endpoints already crossed the boundary, so the
            # offset is the difference of two DSL-domain centres.
            obj = str(relation["object"])
            anchor = str(relation["anchor"])
            shared_goal_mask = stats[obj]["entity_key"] == stats[anchor]["entity_key"]
            measured = float(centers[obj][1] - centers[anchor][1])
            relation["dy"] = _filled_offset(
                relation["dy"],
                measured,
                shared_goal_mask=shared_goal_mask,
                table_axis_size_m=table_width_m,
            )
            debug.append(
                {
                    "type": kind,
                    "object": obj,
                    "anchor": anchor,
                    "dy": relation["dy"],
                    "source": "vlm_normalized_shared_goal_mask"
                    if shared_goal_mask
                    else "goal_rgbd_footprint",
                }
            )
        elif kind == "xy_offset_from":
            # DSL domain: BOTH endpoints already crossed the boundary, so the
            # offset is the difference of two DSL-domain centres.
            obj = str(relation["object"])
            anchor = str(relation["anchor"])
            shared_goal_mask = stats[obj]["entity_key"] == stats[anchor]["entity_key"]
            delta = centers[obj] - centers[anchor]
            relation["dx"] = _filled_offset(
                relation["dx"],
                float(delta[0]),
                shared_goal_mask=shared_goal_mask,
                table_axis_size_m=table_length_m,
            )
            relation["dy"] = _filled_offset(
                relation["dy"],
                float(delta[1]),
                shared_goal_mask=shared_goal_mask,
                table_axis_size_m=table_width_m,
            )
            debug.append(
                {
                    "type": kind,
                    "object": obj,
                    "anchor": anchor,
                    "dx": relation["dx"],
                    "dy": relation["dy"],
                    "source": "vlm_normalized_shared_goal_mask"
                    if shared_goal_mask
                    else "goal_rgbd_footprint",
                }
            )
        elif kind == "evenly_spaced_from_anchor":
            # DSL domain: gaps are measured between DSL-domain footprint ranges,
            # so both the ordering along the axis and the spacing are DSL-native.
            relation["mode"] = "footprint"
            relation["spacing"] = _fill_even_spacing(stats, relation)
            debug.append(
                {
                    "type": kind,
                    "objects": list(map(str, relation["objects"])),
                    "axis": relation["axis"],
                    "mode": relation["mode"],
                    "spacing": relation["spacing"],
                    "source": "goal_rgbd_footprint",
                }
            )
    return {
        "version": 1,
        "method": "streamline_v2_goal_rgbd_dof_fill",
        "units": "meters",
        "source": DSL_NAME,
        "constraints": constraints,
        "debug": debug,
    }


def _mesh_dims_m(scene: TA_Real_Scene, object_ids: list[str]) -> dict[str, dict[str, float]]:
    dims = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        mesh = getattr(obj, "any6d_scaled_mesh", None)
        if not isinstance(mesh, dict):
            raise ValueError(f"{object_id}: missing any6d_scaled_mesh")
        vertices = np.asarray(mesh.get("vertices"), dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(f"{object_id}: invalid any6d_scaled_mesh.vertices shape={vertices.shape}")
        rotation = np.asarray(getattr(obj, "v2_rotation", None), dtype=np.float32)
        if rotation.shape != (3, 3):
            raise ValueError(
                f"{object_id}: v2_rotation must be 3x3 before metric layout rollout, got {rotation.shape}"
            )
        local_size = vertices[:, :2].max(axis=0) - vertices[:, :2].min(axis=0)
        rotated_vertices = vertices @ rotation.T
        footprint = rotated_vertices[:, :2].max(axis=0) - rotated_vertices[:, :2].min(axis=0)
        dims[object_id] = {
            "width": float(local_size[0]),
            "height": float(local_size[1]),
            "x_size": float(footprint[0]),
            "y_size": float(footprint[1]),
        }
    return dims


def _rotation_yaw_deg(R: np.ndarray) -> float:
    R = np.asarray(R, dtype=np.float32)
    if R.shape != (3, 3):
        raise ValueError(f"rotation must be 3x3, got {R.shape}")
    return float(math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))))


def _pose_from_center_rotation(
    center: np.ndarray, rotation: np.ndarray, local_center: np.ndarray
) -> np.ndarray:
    R = np.asarray(rotation, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32)
    local_center = np.asarray(local_center, dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = center - R @ local_center
    return T


def _mesh_vertices(obj: TA_Real_Object, object_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{object_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"{object_id}: invalid any6d_scaled_mesh.vertices shape={vertices.shape}")
    return vertices


def _mesh_z_range_at_pose(obj: TA_Real_Object, object_id: str, pose: np.ndarray) -> tuple[float, float]:
    vertices = _mesh_vertices(obj, object_id)
    vertices_h = np.concatenate([vertices, np.ones((len(vertices), 1), dtype=np.float32)], axis=1)
    world_z = (vertices_h @ np.asarray(pose, dtype=np.float32).T)[:, 2]
    return float(world_z.min()), float(world_z.max())


def _on_top_relations(filled: dict, object_ids: list[str]) -> list[tuple[str, str]]:
    known = set(object_ids)
    relations: list[tuple[str, str]] = []
    for relation in filled.get("constraints", []):
        if not isinstance(relation, dict) or relation.get("type") != "on_top_of":
            continue
        upper = str(relation["object"])
        lower = str(relation["anchor"])
        if upper not in known or lower not in known:
            raise ValueError(f"on_top_of references unknown object: {upper!r}, {lower!r}")
        relations.append((upper, lower))
    return relations


def _compute_filled_layout_pose_overrides(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
) -> tuple[dict[str, np.ndarray], dict[str, dict], list[dict[str, object]]]:
    object_ids = _layout_preview_object_ids(folder, scene)
    dims = _mesh_dims_m(scene, object_ids)
    rotations: dict[str, float] = {}
    render_fix_centers: dict[str, np.ndarray] = {}
    local_centers: dict[str, np.ndarray] = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        pose = np.asarray(getattr(obj, "pose_after_render_fix", None), dtype=np.float32)
        if pose.shape != (4, 4):
            raise ValueError(f"{object_id}: pose_after_render_fix must be 4x4, got {pose.shape}")
        rotation = np.asarray(getattr(obj, "v2_rotation", None), dtype=np.float32)
        if rotation.shape != (3, 3):
            raise ValueError(f"{object_id}: v2_rotation must be 3x3, got {rotation.shape}")
        local_center = _object_local_center(obj, object_id)
        local_centers[object_id] = local_center
        render_fix_centers[object_id] = _world_center_from_pose(pose, local_center)
        rotations[object_id] = _rotation_yaw_deg(rotation)

    # `filled` is in the DSL domain (see _fill_layout_dsl_from_render_fix), so the
    # solve runs entirely in DSL coordinates. Seeded yaw crosses in unchanged: a
    # 180 deg about-z frame change leaves a z-axis rotation's angle invariant.
    convention = convention_from_folder(folder)
    solved = compute_layout_poses(filled["constraints"], object_ids, dims, rotations=rotations)
    pose_overrides: dict[str, np.ndarray] = {}
    centers: dict[str, np.ndarray] = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        rotation = np.asarray(obj.v2_rotation, dtype=np.float32)
        # ---- DOMAIN BOUNDARY: DSL -> world --------------------------------
        # The solved xy leaves the DSL domain here, to be combined with the
        # world-frame z and orientation and become a world pose. z is shared by
        # both frames and crosses unchanged.
        solved_xy_world = convention.dsl_to_world_point(
            [float(solved[object_id]["x"]), float(solved[object_id]["y"])]
        )
        centers[object_id] = np.array(
            [
                float(solved_xy_world[0]),
                float(solved_xy_world[1]),
                float(render_fix_centers[object_id][2]),
            ],
            dtype=np.float32,
        )
        pose_overrides[object_id] = _pose_from_center_rotation(
            centers[object_id], rotation, local_centers[object_id]
        )

    on_top_adjustments: list[dict[str, object]] = []
    on_top = _on_top_relations(filled, object_ids)
    for _ in range(len(on_top)):
        changed = False
        for upper, lower in on_top:
            upper_obj = scene.objects[upper]
            lower_obj = scene.objects[lower]
            upper_bottom, _upper_top = _mesh_z_range_at_pose(upper_obj, upper, pose_overrides[upper])
            _lower_bottom, lower_top = _mesh_z_range_at_pose(lower_obj, lower, pose_overrides[lower])
            target_bottom = lower_top + ON_TOP_CLEARANCE_M
            dz = target_bottom - upper_bottom
            if dz <= 1e-6:
                continue
            centers[upper][2] += float(dz)
            pose_overrides[upper] = _pose_from_center_rotation(
                centers[upper],
                np.asarray(upper_obj.v2_rotation, dtype=np.float32),
                local_centers[upper],
            )
            on_top_adjustments.append(
                {
                    "object": upper,
                    "anchor": lower,
                    "dz": float(dz),
                    "target_bottom_z": float(target_bottom),
                    "anchor_top_z": float(lower_top),
                }
            )
            changed = True
        if not changed:
            break

    pose_debug: dict[str, dict] = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        rotation = np.asarray(obj.v2_rotation, dtype=np.float32)
        center = centers[object_id]
        pose_debug[object_id] = {
            "center": center.tolist(),
            "rotation": rotation.tolist(),
            "T_world_from_local": pose_overrides[object_id].tolist(),
            "render_fix_center": render_fix_centers[object_id].tolist(),
            "local_center": local_centers[object_id].tolist(),
        }
    return pose_overrides, pose_debug, on_top_adjustments


def _layout_mesh_points(obj: TA_Real_Object, object_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{object_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float32)
    faces = np.asarray(mesh.get("faces"), dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"{object_id}: invalid any6d_scaled_mesh.vertices shape={vertices.shape}")
    if faces.ndim == 2 and faces.shape[1] == 3 and len(faces) > 0:
        return np.vstack([vertices, vertices[faces].mean(axis=1).astype(np.float32)])
    return vertices


def _pose_points(points_local: np.ndarray, pose: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate(
        [np.asarray(points_local, dtype=np.float32), np.ones((len(points_local), 1), dtype=np.float32)],
        axis=1,
    )
    return (pts_h @ np.asarray(pose, dtype=np.float32).T)[:, :3].astype(np.float32)


def _layout_footprint_bounds(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, list[float]]]]:
    object_ids = _layout_preview_object_ids(folder, scene)
    pose_overrides, _pose_debug, _on_top_adjustments = _compute_filled_layout_pose_overrides(
        scene, folder, filled
    )
    mins = []
    maxes = []
    objects: dict[str, dict[str, list[float]]] = {}
    for object_id in object_ids:
        points = _pose_points(
            _layout_mesh_points(scene.objects[object_id], object_id), pose_overrides[object_id]
        )[:, :2]
        low = points.min(axis=0).astype(np.float32)
        high = points.max(axis=0).astype(np.float32)
        mins.append(low)
        maxes.append(high)
        objects[object_id] = {"min_xy": low.tolist(), "max_xy": high.tolist()}
    return np.vstack(mins).min(axis=0), np.vstack(maxes).max(axis=0), objects


def _table_allowed_bounds(workspace: dict[str, float], margin_m: float) -> tuple[np.ndarray, np.ndarray]:
    allowed_min = np.array(
        [float(workspace["x_min"]) + margin_m, float(workspace["y_min"]) + margin_m], dtype=np.float32
    )
    allowed_max = np.array(
        [float(workspace["x_max"]) - margin_m, float(workspace["y_max"]) - margin_m], dtype=np.float32
    )
    if np.any(allowed_min >= allowed_max):
        raise ValueError(f"workspace too small for margin {margin_m}m: {workspace}")
    return allowed_min, allowed_max


def _table_snapshot(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    objects: dict[str, dict[str, list[float]]],
) -> dict[str, object]:
    return {
        "min_xy": bbox_min.astype(float).tolist(),
        "max_xy": bbox_max.astype(float).tolist(),
        "size_xy": (bbox_max - bbox_min).astype(float).tolist(),
        "objects": objects,
    }


def _goal_support_relations(
    folder: Path, filled: dict, object_ids: list[str]
) -> tuple[set[frozenset[str]], dict[str, str]]:
    known = set(object_ids)
    support_pairs: set[frozenset[str]] = set()
    support_map: dict[str, str] = {}
    path = Path(folder) / "support_graph.json"
    edges = _load_json(path) if path.is_file() else []
    for upper, lower in list(edges) + _on_top_relations(filled, object_ids):
        upper_id = str(upper)
        lower_id = str(lower)
        if upper_id not in known or lower_id not in known:
            raise ValueError(f"goal support references unknown object: {upper_id!r}, {lower_id!r}")
        if upper_id in support_map and support_map[upper_id] != lower_id:
            raise ValueError(
                f"{upper_id}: multiple goal support objects: {support_map[upper_id]}, {lower_id}"
            )
        support_map[upper_id] = lower_id
    support_pairs.update(_goal_stack_pairs(support_map))
    return support_pairs, support_map


def _goal_stack_pairs(support_map: dict[str, str]) -> set[frozenset[str]]:
    """Every pair within a support chain, not just directly-touching ones.

    The blocking test approximates an object's body as its footprint times a fixed
    GOAL_BLOCK_Z_RANGE_M slab above its resting surface. That slab is far taller
    than a thin object, so in a 3+ level stack it swallows the stack-mates two or
    more levels up -- which are legitimately there, but are not the object's
    direct support and so were never exempt. Refine then chases a violation it can
    only "fix" by dismantling the stack the layout asked for, and never converges.

    Everything in one chain shares one column by construction, so no member can
    block another: exempt the whole chain, not just adjacent pairs.
    """
    neighbors: dict[str, set[str]] = {}
    for upper, lower in support_map.items():
        neighbors.setdefault(upper, set()).add(lower)
        neighbors.setdefault(lower, set()).add(upper)

    pairs: set[frozenset[str]] = set()
    unvisited = set(neighbors)
    while unvisited:
        stack = [unvisited.pop()]
        chain = set(stack)
        while stack:
            for neighbor in neighbors[stack.pop()]:
                if neighbor not in chain:
                    chain.add(neighbor)
                    unvisited.discard(neighbor)
                    stack.append(neighbor)
        members = sorted(chain)
        for i, a_id in enumerate(members):
            for b_id in members[i + 1 :]:
                pairs.add(frozenset((a_id, b_id)))
    return pairs


def _mesh_goal_points_by_object(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    object_ids = _layout_preview_object_ids(folder, scene)
    pose_overrides, _pose_debug, _on_top_adjustments = _compute_filled_layout_pose_overrides(
        scene, folder, filled
    )
    points = {
        object_id: _pose_points(
            _layout_mesh_points(scene.objects[object_id], object_id), pose_overrides[object_id]
        )
        for object_id in object_ids
    }
    return points, pose_overrides


def _xy_gap_and_overlap(
    a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray
) -> dict[str, float]:
    gap_x = max(float(b_min[0] - a_max[0]), float(a_min[0] - b_max[0]), 0.0)
    gap_y = max(float(b_min[1] - a_max[1]), float(a_min[1] - b_max[1]), 0.0)
    overlap_x = max(0.0, float(min(a_max[0], b_max[0]) - max(a_min[0], b_min[0])))
    overlap_y = max(0.0, float(min(a_max[1], b_max[1]) - max(a_min[1], b_min[1])))
    return {"gap_x": gap_x, "gap_y": gap_y, "overlap_x": overlap_x, "overlap_y": overlap_y}


def _aabb_xy_close(
    a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray, margin: float
) -> bool:
    row = _xy_gap_and_overlap(a_min, a_max, b_min, b_max)
    return row["gap_x"] <= margin and row["gap_y"] <= margin


def _directional_goal_block(
    target_id: str,
    blocker_id: str,
    points: dict[str, np.ndarray],
    support_map: dict[str, str],
    cfg: DependencyGraphConfig,
) -> dict[str, object] | None:
    target_points = points[target_id]
    blocker_points = points[blocker_id]
    support_id = support_map.get(target_id)
    if support_id is not None:
        support_points = points[support_id]
        base_z = float(support_points[:, 2].max())
    else:
        base_z = float(cfg.table_z)
    in_footprint = points_in_xy_footprint(blocker_points, target_points, cfg.footprint_cell)
    if not bool(in_footprint.any()):
        return None
    z = blocker_points[in_footprint, 2]
    # The whole column above the resting surface, not a slab: the object is lowered
    # in from above, so an overhang blocks it just as a neighbour on the table does.
    z_ok = z >= base_z - cfg.distance_3d_threshold
    if not bool(z_ok.any()):
        return None
    blocked_z = z[z_ok]
    return {
        "target": target_id,
        "blocker": blocker_id,
        "blocking_points": int(blocked_z.size),
        "points_in_footprint": int(in_footprint.sum()),
        "base_z": base_z,
        "z_range": [float(blocked_z.min()), float(blocked_z.max())],
    }


def _pair_goal_block_violations(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
) -> list[dict[str, object]]:
    cfg = DependencyGraphConfig()
    all_object_ids = _layout_preview_object_ids(folder, scene)
    object_ids = list(all_object_ids)
    support_pairs, support_map = _goal_support_relations(folder, filled, all_object_ids)
    support_pairs = set(support_pairs) | _in_holder_exempt_pairs(filled)
    points, _pose_overrides = _mesh_goal_points_by_object(scene, folder, filled)
    aabbs = {object_id: (pts.min(axis=0), pts.max(axis=0)) for object_id, pts in points.items()}
    pair_rows: dict[frozenset[str], dict[str, object]] = {}
    for i, a_id in enumerate(object_ids):
        a_min, a_max = aabbs[a_id]
        for b_id in object_ids[i + 1 :]:
            if frozenset((a_id, b_id)) in support_pairs:
                continue
            b_min, b_max = aabbs[b_id]
            if not _aabb_xy_close(a_min, a_max, b_min, b_max, cfg.footprint_cell):
                continue
            directional = []
            for target_id, blocker_id in ((a_id, b_id), (b_id, a_id)):
                row = _directional_goal_block(target_id, blocker_id, points, support_map, cfg)
                if row is not None:
                    directional.append(row)
            if not directional:
                continue
            pair_key = frozenset((a_id, b_id))
            a_center = points[a_id].mean(axis=0)
            b_center = points[b_id].mean(axis=0)
            gap_overlap = _xy_gap_and_overlap(a_min, a_max, b_min, b_max)
            pair_rows[pair_key] = {
                "objects": [a_id, b_id],
                "directions": directional,
                "blocking_points": int(sum(int(row["blocking_points"]) for row in directional)),
                "center_delta_xy": (b_center[:2] - a_center[:2]).astype(float).tolist(),
                "aabb": {
                    a_id: {"min": a_min.astype(float).tolist(), "max": a_max.astype(float).tolist()},
                    b_id: {"min": b_min.astype(float).tolist(), "max": b_max.astype(float).tolist()},
                },
                **gap_overlap,
            }
    return sorted(
        pair_rows.values(),
        key=lambda item: (-int(item["blocking_points"]), str(item["objects"])),
    )


def _spacing_writer(
    constraints: list[dict[str, object]], a_id: str, b_id: str, axis: str
) -> tuple[int, str] | None:
    for index, relation in enumerate(constraints):
        if not isinstance(relation, dict) or relation.get("type") != "evenly_spaced_from_anchor":
            continue
        if relation.get("axis") != axis:
            continue
        objects = [str(value) for value in relation.get("objects", [])]
        if a_id in objects and b_id in objects:
            return index, "spacing"
    return None


def _axis_key(axis: str) -> str:
    if axis not in {"x", "y"}:
        raise ValueError(f"axis must be x or y, got {axis!r}")
    return "dx" if axis == "x" else "dy"


def _offset_key_for_axis(relation: dict[str, object], axis: str) -> str | None:
    key = _axis_key(axis)
    kind = relation.get("type")
    if kind == "xy_offset_from" and key in relation:
        return key
    if kind == f"{axis}_offset_from" and key in relation:
        return key
    return None


def _same_line_axis(relation: dict[str, object]) -> str | None:
    kind = relation.get("type")
    if kind == "in_same_vertical_line":
        return "x"
    if kind == "in_same_horizontal_line":
        return "y"
    return None


def _axis_dependencies(constraints: list[dict[str, object]], axis: str) -> dict[str, set[str]]:
    deps: dict[str, set[str]] = {}
    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = relation.get("type")
        if _offset_key_for_axis(relation, axis) is not None:
            deps.setdefault(str(relation["anchor"]), set()).add(str(relation["object"]))
        elif _same_line_axis(relation) == axis:
            anchor = str(relation["anchor"])
            for object_id in map(str, relation.get("objects", [])):
                if object_id != anchor:
                    deps.setdefault(anchor, set()).add(object_id)
        elif kind == "evenly_spaced_from_anchor" and relation.get("axis") == axis:
            anchor = str(relation["anchor"])
            for object_id in map(str, relation.get("objects", [])):
                if object_id != anchor:
                    deps.setdefault(anchor, set()).add(object_id)
    return deps


def _axis_dependents(constraints: list[dict[str, object]], object_id: str, axis: str) -> set[str]:
    deps = _axis_dependencies(constraints, axis)
    seen = {object_id}
    stack = [object_id]
    while stack:
        current = stack.pop()
        for child in deps.get(current, set()):
            if child in seen:
                continue
            seen.add(child)
            stack.append(child)
    return seen


def _axis_definition_writer(
    constraints: list[dict[str, object]],
    object_id: str,
    axis: str,
    *,
    seen: set[str] | None = None,
) -> tuple[int, str, str] | None:
    seen = set() if seen is None else seen
    if object_id in seen:
        return None
    seen.add(object_id)
    field = axis
    for index in range(len(constraints) - 1, -1, -1):
        relation = constraints[index]
        if not isinstance(relation, dict):
            continue
        kind = relation.get("type")
        if kind == f"table_{field}" and relation.get("object") == object_id:
            return index, field, object_id
        if kind == "table_xy" and relation.get("object") == object_id:
            return index, field, object_id
        key = _offset_key_for_axis(relation, axis)
        if key is not None and relation.get("object") == object_id:
            return index, key, object_id
        if (
            kind == "evenly_spaced_from_anchor"
            and relation.get("axis") == axis
            and object_id in relation.get("objects", [])
        ):
            return index, "spacing", object_id
        if (
            _same_line_axis(relation) == axis
            and object_id in relation.get("objects", [])
            and object_id != relation.get("anchor")
        ):
            return _axis_definition_writer(constraints, str(relation["anchor"]), axis, seen=seen)
    return None


def _edit_affected_count(
    constraints: list[dict[str, object]], relation_index: int, key: str, writer_object: str, axis: str
) -> int:
    relation = constraints[relation_index]
    if isinstance(relation, dict) and key == "spacing":
        return len({str(value) for value in relation.get("objects", [])})
    return len(_axis_dependents(constraints, writer_object, axis))


def _field_edit_for_object(
    constraints: list[dict[str, object]],
    violation: dict[str, object],
    object_id: str,
    axis: str,
    amount: float,
) -> dict[str, object] | None:
    a_id, b_id = [str(value) for value in violation["objects"]]
    center_delta = np.asarray(violation["center_delta_xy"], dtype=np.float32)
    idx = 0 if axis == "x" else 1
    direction = 1.0 if float(center_delta[idx]) >= 0.0 else -1.0
    sign = -direction if object_id == a_id else direction
    writer = _axis_definition_writer(constraints, object_id, axis)
    if writer is None:
        return None
    relation_index, key, writer_object = writer
    delta = amount if key == "spacing" else sign * amount
    return {
        "kind": "spacing" if key == "spacing" else "field",
        "object": object_id,
        "writer_object": writer_object,
        "axis": axis,
        "relation_index": relation_index,
        "key": key,
        "delta": float(delta),
        "affected_count": _edit_affected_count(constraints, relation_index, key, writer_object, axis),
    }


def _violation_xy_area(violation: dict[str, object], object_id: str) -> float:
    row = violation.get("aabb", {}).get(object_id)
    if not isinstance(row, dict):
        return float("inf")
    mn = np.asarray(row["min"], dtype=np.float32)
    mx = np.asarray(row["max"], dtype=np.float32)
    size = np.maximum(mx[:2] - mn[:2], 0.0)
    return float(size[0] * size[1])


def _direct_pair_refine_edit(
    constraints: list[dict[str, object]],
    violation: dict[str, object],
    preferred_axis: str,
) -> dict[str, object] | None:
    a_id, b_id = [str(value) for value in violation["objects"]]
    axis = preferred_axis
    spacing = _spacing_writer(constraints, a_id, b_id, axis)
    if spacing is not None:
        relation_index, key = spacing
        return {
            "kind": "spacing",
            "axis": axis,
            "relation_index": relation_index,
            "key": key,
            "delta": float(_goal_block_refine_amount(violation, axis)),
            "affected_count": _edit_affected_count(constraints, relation_index, key, "", axis),
        }
    for index in range(len(constraints) - 1, -1, -1):
        relation = constraints[index]
        if not isinstance(relation, dict):
            continue
        obj = str(relation.get("object"))
        anchor = str(relation.get("anchor"))
        if {obj, anchor} != {a_id, b_id}:
            continue
        key = _offset_key_for_axis(relation, axis)
        if key is None:
            continue
        edit = _field_edit_for_object(
            constraints, violation, obj, axis, _goal_block_refine_amount(violation, axis)
        )
        if edit is None:
            continue
        return edit
    return None


def _goal_block_refine_amount(violation: dict[str, object], axis: str) -> float:
    overlap = float(violation[f"overlap_{axis}"])
    gap = float(violation[f"gap_{axis}"])
    if overlap > 0.0:
        return overlap + GOAL_BLOCK_REFINE_CLEARANCE_M
    return max(GOAL_BLOCK_REFINE_CLEARANCE_M - gap, GOAL_BLOCK_REFINE_CLEARANCE_M)


def _goal_block_refine_edit(filled: dict, violation: dict[str, object]) -> dict[str, object] | None:
    constraints = filled["constraints"]
    a_id, b_id = [str(value) for value in violation["objects"]]
    center_delta = np.asarray(violation["center_delta_xy"], dtype=np.float32)
    axis = "y" if abs(float(center_delta[1])) > abs(float(center_delta[0])) else "x"
    amount = _goal_block_refine_amount(violation, axis)
    direct = _direct_pair_refine_edit(constraints, violation, axis)
    if direct is not None:
        return direct
    candidates = [
        edit
        for edit in (
            _field_edit_for_object(constraints, violation, a_id, axis, amount),
            _field_edit_for_object(constraints, violation, b_id, axis, amount),
        )
        if edit is not None
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda edit: (
            int(edit["affected_count"]),
            _violation_xy_area(violation, str(edit["object"])),
            str(edit["object"]),
        ),
    )


def _goal_block_refine_edits(
    filled: dict, violations: list[dict[str, object]]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    edits: list[dict[str, object]] = []
    missing: list[dict[str, object]] = []
    for violation in violations:
        edit = _goal_block_refine_edit(filled, violation)
        if edit is None:
            missing.append(violation)
            continue
        edits.append({**edit, "violation": violation})
    return edits, missing


def _merge_refine_delta(existing: float | None, delta: float, *, positive_only: bool) -> float:
    if existing is None:
        return float(delta)
    if positive_only:
        return float(max(existing, delta))
    if existing == 0.0 or delta == 0.0 or (existing > 0.0) == (delta > 0.0):
        return float(existing if abs(existing) >= abs(delta) else delta)
    return float(existing if abs(existing) >= abs(delta) else delta)


def _apply_relation_edits(filled: dict, edits: list[dict[str, object]]) -> dict:
    candidate = json.loads(json.dumps(filled))
    merged: dict[tuple[int, str], float] = {}
    for edit in edits:
        relation_index = int(edit["relation_index"])
        key = str(edit["key"])
        delta = float(edit["delta"])
        merge_key = (relation_index, key)
        positive_only = key == "spacing"
        merged[merge_key] = _merge_refine_delta(merged.get(merge_key), delta, positive_only=positive_only)
    for (relation_index, key), delta in sorted(merged.items()):
        relation = candidate["constraints"][relation_index]
        relation[key] = float(relation[key]) + float(delta)
    return candidate


def _real_points_at_pose(scene: TA_Real_Scene, object_id: str, pose: np.ndarray) -> np.ndarray:
    """The object's real partial cloud carried to its goal pose.

    Filter first, then transform -- the same order the v0703 solver uses.
    ``robust_inlier_points`` trims to a *per-axis* quantile box, so it is not
    rotation invariant: filtering after a yaw would keep a different subset than
    the solver keeps, and the two would then disagree about who is blocking whom.
    """
    from organize_it.modules.masked_depth_pointcloud import robust_inlier_points

    obj = scene.objects[object_id]
    voxels = np.asarray(getattr(obj, "real_voxels", None), dtype=np.float32)
    if voxels.ndim != 2 or voxels.shape[1] != 3 or len(voxels) == 0:
        raise ValueError(f"{object_id}: real_voxels must be non-empty Nx3, got {voxels.shape}")
    original = np.asarray(getattr(obj, "any6d_original_pose", None), dtype=np.float32)
    if original.shape != (4, 4):
        raise ValueError(f"{object_id}: any6d_original_pose must be 4x4, got {original.shape}")
    T_delta = np.asarray(pose, dtype=np.float32) @ np.linalg.inv(original).astype(np.float32)
    return _pose_points(robust_inlier_points(voxels), T_delta).astype(np.float64)


def _in_holder_pairs(filled: dict) -> list[tuple[str, str]]:
    return [
        (str(relation["object"]), str(relation["holder"]))
        for relation in filled.get("constraints", [])
        if isinstance(relation, dict) and relation.get("type") == "in_holder"
    ]


def _in_holder_exempt_pairs(filled: dict) -> set[frozenset[str]]:
    """A holder and its contents do not block each other -- but they block everyone else.

    Dropping held objects from the collision check entirely (as this code used to)
    hides real conflicts: a pair of scissors in a pen holder still has to not land
    on the book. The v0703 solver exempts exactly these pairs, so match it.
    """
    contents: dict[str, set[str]] = {}
    for object_id, holder in _in_holder_pairs(filled):
        contents.setdefault(holder, set()).add(object_id)
    pairs: set[frozenset[str]] = set()
    for holder, held in contents.items():
        members = sorted(held | {holder})
        for i, a_id in enumerate(members):
            for b_id in members[i + 1 :]:
                pairs.add(frozenset((a_id, b_id)))
    return pairs


def _unified_fields(
    scene: TA_Real_Scene,
    folder: Path,
    filled: dict,
    object_ids: list[str],
) -> tuple[list[UnifiedField], list[set[str]]]:
    """The two geometry fields the solver consumes, plus the rigid stack groups."""
    pose_overrides, _pose_debug, _on_top = _compute_filled_layout_pose_overrides(scene, folder, filled)
    support_pairs, support_map = _goal_support_relations(folder, filled, object_ids)
    holder_pairs = _in_holder_pairs(filled)
    exempt = set(support_pairs) | _in_holder_exempt_pairs(filled)
    collide_ids = list(object_ids)

    mesh_points = {
        object_id: _pose_points(
            _layout_mesh_points(scene.objects[object_id], object_id), pose_overrides[object_id]
        ).astype(np.float64)
        for object_id in object_ids
    }
    real_points = {
        object_id: _real_points_at_pose(scene, object_id, pose_overrides[object_id])
        for object_id in object_ids
    }
    fields = [
        UnifiedField(
            name=name,
            points=points,
            collide_ids=collide_ids,
            contain_ids=list(object_ids),
            support_map=support_map,
            exempt_pairs=exempt,
            check_3d=(name == "mesh"),
        )
        for name, points in (("mesh", mesh_points), ("real_pt", real_points))
    ]
    stack_pairs = [tuple(sorted(pair)) for pair in support_pairs]
    rigid = rigid_groups_from_relations(object_ids, stack_pairs + holder_pairs)
    return fields, rigid


def _bake_positions_into_dsl(
    filled: dict,
    solved_centers: dict[str, np.ndarray],
    deltas: dict[str, np.ndarray],
    summary: dict[str, object],
    convention: DslAxisConvention = SIM_CONVENTION,
) -> dict:
    """Rewrite the DSL so its solution *is* the optimized layout.

    The relational constraints are already realized in the optimized geometry, so
    the XY-determining relations are replaced by one absolute ``table_xy`` per
    object. ``on_top_of`` / ``in_holder`` / ``align_axis`` survive because they
    still carry meaning downstream, and the pre-optimization constraints are kept
    under ``source_constraints`` for the record.
    """
    baked = json.loads(json.dumps(filled))
    source = baked.get("constraints", [])
    held = {object_id for object_id, _holder in _in_holder_pairs(baked)}
    keep_types = {"align_axis", "on_top_of", "in_holder"}
    # table_xy first: in_holder resolves its object's x/y from the holder, so the
    # holder must already be placed when the solver reaches it.
    constraints: list[dict[str, object]] = []
    for object_id in sorted(solved_centers):
        if object_id in held:
            continue  # in_holder already pins x/y to the holder
        center = np.asarray(solved_centers[object_id], dtype=np.float64)[:2] + np.asarray(
            deltas.get(object_id, np.zeros(2)), dtype=np.float64
        )
        # DOMAIN BOUNDARY (world -> DSL): the solved centres and optimizer deltas are
        # world-frame, and writing them back into a DSL constraint is an entry into
        # the DSL domain like any other. The DSL must never hold world coordinates.
        center = convention.world_to_dsl_point(center)
        constraints.append(
            {"type": "table_xy", "object": object_id, "x": float(center[0]), "y": float(center[1])}
        )
    constraints.extend(
        relation for relation in source if isinstance(relation, dict) and relation.get("type") in keep_types
    )
    baked["source_constraints"] = source
    baked["constraints"] = constraints
    baked["method"] = f"{filled.get('method', 'streamline_v2_dof_fill')}+unified_layout_optimization"
    baked["layout_refine"] = summary
    return baked


def _bake_relational_dsl(
    filled: dict,
    solved_centers: dict,
    deltas: dict,
    even_gaps: list,
    convention: DslAxisConvention = SIM_CONVENTION,
) -> dict:
    """The relaxed layout as a RELATIONAL DSL, kept for the record / closed-loop fix.

    Topology is untouched -- align_axis, in_same_*_line, on_top_of, in_holder stay as
    written. The metric values are re-measured from the relaxed poses: table_xy/x/y
    anchors and every ``*_offset_from`` become the actual relaxed positions / gaps, and
    each evenly_spaced group's ``spacing`` becomes its relaxed mean gap (footprint or
    centre per the group's own mode).
    """
    # DOMAIN BOUNDARY (world -> DSL): solved centres and optimizer deltas are
    # world-frame; every metric re-measured below is written back into DSL
    # constraints, so the positions cross into the DSL domain here. Offsets are
    # then differences of two DSL-domain positions, as everywhere else.
    final = {
        oid: convention.world_to_dsl_point(
            np.asarray(solved_centers[oid], dtype=np.float64)[:2]
            + np.asarray(deltas.get(oid, (0.0, 0.0)), dtype=np.float64)
        )
        for oid in solved_centers
    }
    even_mean = {frozenset(g["objects"]): (float(g["mean_gap_m"]), list(g["objects"])) for g in even_gaps}
    out = json.loads(json.dumps(filled))
    new_constraints = []
    for c in filled.get("constraints", []):
        if not isinstance(c, dict):
            new_constraints.append(c)
            continue
        nc = dict(c)
        kind = str(c.get("type"))
        o, a = str(c.get("object")), str(c.get("anchor"))
        if kind == "table_xy" and o in final:
            nc["x"], nc["y"] = float(final[o][0]), float(final[o][1])
        elif kind == "table_x" and o in final:
            nc["x"] = float(final[o][0])
        elif kind == "table_y" and o in final:
            nc["y"] = float(final[o][1])
        elif kind == "x_offset_from" and o in final and a in final:
            nc["dx"] = float(final[o][0] - final[a][0])
        elif kind == "y_offset_from" and o in final and a in final:
            nc["dy"] = float(final[o][1] - final[a][1])
        elif kind == "xy_offset_from" and o in final and a in final:
            nc["dx"], nc["dy"] = float(final[o][0] - final[a][0]), float(final[o][1] - final[a][1])
        elif kind == "evenly_spaced_from_anchor":
            hit = even_mean.get(frozenset(str(v) for v in c.get("order", c.get("objects", []))))
            if hit is not None:
                nc["spacing"], nc["order"] = hit[0], hit[1]
        new_constraints.append(nc)
    out["constraints"] = new_constraints
    out["method"] = f"{filled.get('method', '')}+spring_relax_relational"
    return out


def _save_optimized_topdown(
    fields, deltas, allowed_min, allowed_max, workspace, folder, summary, out_dir=None
) -> None:
    """Two-field top-down of the relaxed layout: cells at the relaxed pose, inner dashed
    margin, outer solid table. Best-effort -- a render failure never breaks the step."""
    if out_dir is None:
        out_dir = _dof_filling_dir(folder)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle

        from .spring_layout_optimization import CELL_M, _cells
    except Exception:
        return
    try:
        tmin = np.array([workspace["x_min"], workspace["y_min"]], dtype=np.float64)
        tmax = np.array([workspace["x_max"], workspace["y_max"]], dtype=np.float64)
        amin, amax = np.asarray(allowed_min, dtype=np.float64), np.asarray(allowed_max, dtype=np.float64)

        # This figure is for a human, so it is drawn in the DSL orientation (+x to the
        # right, +y away from the viewer) instead of the raw world frame -- it then reads
        # the same way round as the goal image. View-only: the geometry solved above is
        # untouched, and in sim the conversion is the identity.
        convention = convention_from_folder(folder)

        def _view(points):
            return convention.world_to_dsl_point(np.asarray(points, dtype=np.float64))[..., :2]

        # A negated axis swaps a box's corners, so re-derive min/max after converting.
        tbox = _view(np.stack([tmin, tmax]))
        tmin, tmax = tbox.min(axis=0), tbox.max(axis=0)
        abox = _view(np.stack([amin, amax]))
        amin, amax = abox.min(axis=0), abox.max(axis=0)

        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        lo = tmin.copy()
        hi = tmax.copy()
        fig, axes = plt.subplots(1, len(fields), figsize=(7.5 * len(fields), 7), squeeze=False)
        for ax, fld in zip(axes[0], fields):
            ax.add_patch(Rectangle(tmin, *(tmax - tmin), fill=False, ec="0.15", ls="-", lw=1.8))
            ax.add_patch(Rectangle(amin, *(amax - amin), fill=False, ec="0.55", ls="--", lw=1.2))
            for i, o in enumerate(fld.points):
                pts = np.ascontiguousarray(fld.points[o][:, :2], dtype=np.float64)
                c = _cells(pts, CELL_M) + np.asarray(deltas.get(o, (0.0, 0.0)))
                if len(c) == 0:
                    continue
                c = _view(c)
                lo = np.minimum(lo, c.min(axis=0))
                hi = np.maximum(hi, c.max(axis=0))
                rects = [Rectangle((x - CELL_M / 2, y - CELL_M / 2), CELL_M, CELL_M) for x, y in c]
                ax.add_collection(
                    PatchCollection(rects, facecolor=colors[i % 20], alpha=0.75, edgecolor="none")
                )
                ax.annotate(o, c.mean(0), fontsize=6, ha="center", va="center", color="0.1")
            ax.set_aspect("equal")
            ax.set_title(fld.name, fontsize=11)
        for ax in axes[0]:
            ax.set_xlim(lo[0] - 0.03, hi[0] + 0.03)
            ax.set_ylim(lo[1] - 0.03, hi[1] + 0.03)
        fig.suptitle(
            f"{folder.name}  status={summary.status}  max_viol={summary.max_violation_m * 1000:.1f}mm  "
            "(solid=table, dashed=margin; DSL view: +x right, +y away from viewer)",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(out_dir / OPTIMIZED_TOPDOWN_NAME, dpi=110)
        plt.close(fig)
    except Exception as exc:
        print(f"[layout_dof_filling] optimized topdown render failed for {folder.name}: {exc}", flush=True)


def _unified_refine_filled_layout_dsl(
    scene: TA_Real_Scene, folder: Path, filled: dict, out_dir: Path | None = None
) -> dict:
    """Layout solve: one optimization for collisions *and* the table edge.

    ``out_dir`` is where the relaxed relational DSL / top-down / refine summary go;
    it defaults to the legacy ``step_I_dof_filling`` dir (kept for the ablation
    pipelines). The mainline Step J passes ``step_J_layout_optimization``.
    """
    from organize_it.modules.layout_optimization import load_tabletop_workspace_bounds

    from .spring_layout_relax import relax_layout
    from .real_pt_transform import _real_pt_goal_states_from_dsl

    if out_dir is None:
        out_dir = _dof_filling_dir(folder)
    object_ids = _layout_preview_object_ids(folder, scene)
    workspace = load_tabletop_workspace_bounds(folder)
    allowed_min, allowed_max = _table_allowed_bounds(workspace, TABLE_BOUNDARY_MARGIN_M)

    # Fields: the mesh at its goal pose, and the real partial cloud ALREADY squared to
    # horizontal/vertical by the same PCA yaw Step J used (base + PCA, no refine). The
    # PCA moves here so the layout optimises the footprint that will actually be
    # teleported, not the pre-PCA one -- which is why Step J no longer needs to refine.
    fields, _rigid = _unified_fields(scene, folder, filled, object_ids)
    real_states = _real_pt_goal_states_from_dsl(
        scene, folder, filled, filled["constraints"], apply_refine=False
    )
    for fld in fields:
        if fld.name == "real_pt":
            fld.points = {oid: np.asarray(real_states[oid]["points"], dtype=np.float64) for oid in object_ids}

    # Explicit force relaxation over both fields; it derives the DOF forest and springs
    # from the relational DSL itself. No polish_towards_intent -- relax preserves the
    # DSL intent through its springs, unlike the projection solver that pass repaired.
    deltas, summary = relax_layout(fields, filled["constraints"], object_ids, allowed_min, allowed_max)
    degraded = summary.status not in ("relaxed", "clean_relaxed_lines")
    if degraded:
        print(
            f"[layout_dof_filling] DEGRADED Step I layout scene={folder.name}: status={summary.status} "
            f"{[(row.get('field'), row['objects']) for row in summary.violations]}",
            flush=True,
        )

    _pose_overrides, pose_debug, _on_top = _compute_filled_layout_pose_overrides(scene, folder, filled)
    solved_centers = {
        object_id: np.asarray(row["center"], dtype=np.float64) for object_id, row in pose_debug.items()
    }

    # Compose the layout's per-object XY translation onto the real cloud's (goal-pose +
    # PCA) transform and store it, so Step P1 reads the whole goal transform off Step I
    # and no longer depends on Step J re-solving the DSL.
    for object_id in object_ids:
        dxy = np.asarray(deltas.get(object_id, (0.0, 0.0)), dtype=np.float32)
        t_shift = np.eye(4, dtype=np.float32)
        t_shift[0, 3], t_shift[1, 3] = float(dxy[0]), float(dxy[1])
        t_goal = t_shift @ np.asarray(real_states[object_id]["T_delta"], dtype=np.float32)
        scene.objects[object_id].v2_real_pt_transform = t_goal.tolist()

    refined_summary = summary.to_json()
    refined_summary["displacements"] = {
        object_id: np.asarray(value, dtype=float).tolist() for object_id, value in sorted(deltas.items())
    }
    baked = _bake_positions_into_dsl(
        filled, solved_centers, deltas, refined_summary, convention_from_folder(folder)
    )

    # Extra layout-opt artifacts: the relaxed layout as a relational DSL (for the record /
    # closed-loop fix) and a two-field top-down of the relaxed poses.
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / OPTIMIZED_RELATIONAL_DSL_NAME,
        _bake_relational_dsl(
            filled, solved_centers, deltas, summary.even_gaps, convention_from_folder(folder)
        ),
    )
    _save_optimized_topdown(fields, deltas, allowed_min, allowed_max, workspace, folder, summary, out_dir)

    # Independent referee: re-derive the baked layout and re-check it against the
    # planner predicate. Disagreement degrades (best-effort), it does not abort -- the
    # offline verifier makes the final call, same as the DEGRADED solver path.
    baked_fields, baked_rigid = _unified_fields(scene, folder, baked, object_ids)
    residual, _shifts = validate_layout(baked_fields, baked_rigid, allowed_min, allowed_max)
    violations = _pair_goal_block_violations(scene, folder, baked)
    if residual or violations:
        degraded = True
    refined_summary["status"] = baked["layout_refine"]["status"] = "degraded" if degraded else "clean"
    bbox_min, bbox_max, objects = _layout_footprint_bounds(scene, folder, baked)
    _write_json(
        out_dir / LAYOUT_REFINE_SUMMARY_NAME,
        {
            **refined_summary,
            "field": "mesh_goal+real_pt_goal",
            "margin_m": TABLE_BOUNDARY_MARGIN_M,
            "allowed_min_xy": allowed_min.astype(float).tolist(),
            "allowed_max_xy": allowed_max.astype(float).tolist(),
            "after": _table_snapshot(bbox_min, bbox_max, objects),
            "residual_violations": residual,
            "planner_predicate_violations": violations,
        },
    )
    return baked


def _apply_filled_layout(
    scene: TA_Real_Scene, folder: Path, filled: dict, out_dir: Path | None = None
) -> dict[str, np.ndarray]:
    pose_overrides, pose_debug, on_top_adjustments = _compute_filled_layout_pose_overrides(
        scene, folder, filled
    )
    for object_id, row in pose_debug.items():
        scene.objects[object_id].v2_position = list(row["center"])
    if out_dir is None:
        out_dir = _dof_filling_dir(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        out_dir / FILLED_LAYOUT_POSES_NAME,
        {
            "version": 1,
            "coordinate": "world_m",
            "objects": pose_debug,
            "on_top_adjustments": on_top_adjustments,
        },
    )
    render = render_scene(scene, pose_overrides=pose_overrides, collect_depth_stats=False)
    rgb = (np.clip(render.rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    cv2.imwrite(str(out_dir / FILLED_LAYOUT_RENDER_NAME), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return pose_overrides


def run_dof_fill(scene: TA_Real_Scene, folder: Path) -> dict:
    """Step I stage 2: fill the metric-DSL degrees of freedom from the render-fix
    poses and persist the UNREFINED, fill-only DSL.

    This is the boundary between Step I (render_fix + dof_fill) and Step J (layout
    optimization): Step J reads this raw DSL and relaxes it. No collision/table-edge
    solve happens here.
    """
    filled = _fill_layout_dsl_from_render_fix(scene, folder)
    raw_path = _raw_filled_layout_path(folder)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(raw_path, filled)
    return filled


def run_layout_optimization(scene: TA_Real_Scene, folder: Path) -> dict:
    """Step J: relax the unrefined filled DSL (collisions + table edge in one
    optimization), write the refined DSL, the goal transform (``v2_real_pt_transform``),
    the relational-DSL / top-down debug artifacts, and apply the layout to ``scene``.

    Reads the raw DSL produced by :func:`run_dof_fill`. All Step J outputs -- the
    refined DSL (where Step P1 reads it), the refine summary, relational DSL,
    top-down and filled render -- go to ``step_J_layout_optimization/``.
    """
    filled = _load_json(_raw_filled_layout_path(folder))
    out_dir = _layout_opt_dir(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    refined = _unified_refine_filled_layout_dsl(scene, folder, filled, out_dir=out_dir)
    _write_json(_refined_layout_path(folder), refined)
    _apply_filled_layout(scene, folder, refined, out_dir=out_dir)
    return refined
