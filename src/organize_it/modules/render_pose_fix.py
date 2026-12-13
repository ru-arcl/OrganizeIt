#!/usr/bin/env python3
"""Generate per-object pose candidate render sheets."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from organize_it.modules.masked_depth_pointcloud import backproject_world, masked_world_points
from organize_it.modules.nvdiffrast_scene_renderer import SceneRender, render_scene
from organize_it.modules.object_id_utils import is_table_object_id


TILE_SIZE = 160
CROP_MARGIN_RATIO = 0.18
GRID_COLS = 12
NORMALIZED_MASK_SIZE = 64
NORMALIZED_MASK_MIN_COMPONENT_RATIO = 0.05
DEPTH_COST_WEIGHT_PER_MM = 0.001
COLOR_COST_WEIGHT = 0.2
TOP_K_HIGHLIGHT = 10
RGBTRACK_TRANSLATION_FIDELITY_THRESHOLD_M = 0.10

# SE2/SE3 per-object classification written by Step after_F. Kept as literal path
# components to avoid a modules -> streamline_v2 import dependency. An object with
# no recorded mode falls back to SE3 (conservative: keeps the full candidate set).
SE3_DETECTION_REL_PATH = ("step_F_reference_assignment", "se3_detection.json")
DEFAULT_SE3_MODE = "SE3"

# DISABLED: force an object flagged ``starts_off_table`` (stacked on/in another in the
# current scene) through the full SE3 candidate set. The theory was that a stacked
# object may rest non-upright. But the current support graph is a 2D-VLM guess and emits
# false "A on B" edges for merely adjacent objects (e.g. oi_0001's coffee_cup standing on
# the table beside the phone -> a spurious [coffee_cup, phone] edge), which then overrode a
# clean SE2 verdict into 73 candidates. Until the support graph is geometry-checked, trust
# the after_F SE2/SE3 verdict directly and leave this off.
FORCE_SE3_WHEN_OFF_TABLE = False


def matrix4(value: Any, name: str, obj_id: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f"{obj_id}: {name} must be 4x4")
    return arr


def mesh_vertices(obj: Any, obj_id: str) -> np.ndarray:
    mesh = getattr(obj, "any6d_scaled_mesh", None)
    if not isinstance(mesh, dict):
        raise ValueError(f"{obj_id}: missing any6d_scaled_mesh")
    vertices = np.asarray(mesh.get("vertices"), dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or len(vertices) == 0:
        raise ValueError(f"{obj_id}: invalid any6d_scaled_mesh.vertices shape={vertices.shape}")
    return vertices[:, :3]


def pose_before_render_fix(obj: Any, obj_id: str) -> np.ndarray:
    T_v2_rgbtrack = getattr(obj, "v2_rgb_track_pose", None)
    if T_v2_rgbtrack is not None:
        return matrix4(T_v2_rgbtrack, "v2_rgb_track_pose", obj_id)
    T_original = matrix4(getattr(obj, "any6d_original_pose", None), "any6d_original_pose", obj_id)
    T_pre = matrix4(getattr(obj, "pre_Transform", None), "pre_Transform", obj_id)
    return T_pre @ T_original


def load_layout_axis_constraints(folder: Path) -> dict[str, str]:
    path = folder / "layout_dsl.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for relation in data.get("constraints") or []:
        if not isinstance(relation, dict) or relation.get("type") != "align_axis":
            continue
        axis = str(relation.get("axis", "")).lower()
        if axis in {"horizontal", "vertical"}:
            out[str(relation["object"])] = axis
    return out


def load_object_se3_modes(scene_folder: Path) -> dict[str, str]:
    """Read ``{object_id: "SE2"|"SE3"}`` from Step after_F's ``se3_detection.json``.

    Returns an empty mapping if the file is absent or malformed; the caller then
    falls back to :data:`DEFAULT_SE3_MODE` per object.
    """
    path = Path(scene_folder).joinpath(*SE3_DETECTION_REL_PATH)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    result = data.get("objects_result") if isinstance(data, dict) else None
    if not isinstance(result, dict):
        return {}
    modes: dict[str, str] = {}
    for object_id, info in result.items():
        if isinstance(info, dict) and info.get("mode") in {"SE2", "SE3"}:
            modes[str(object_id)] = str(info["mode"])
    return modes


def local_main_axis_xy(vertices_local: np.ndarray) -> np.ndarray:
    xy = np.asarray(vertices_local[:, :2], dtype=np.float32)
    xy = xy - xy.mean(axis=0, keepdims=True)
    cov = xy.T @ xy
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    axis = vecs[:, int(np.argmax(vals))]
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("local main axis has zero length")
    return (axis / norm).astype(np.float32)


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


# The six "which cube face points down" canonical base orientations. A candidate
# orientation is one of these composed with a yaw (rotation about world +z, the
# anti-gravity axis). World frame convention: +x = horizontal, +y = vertical,
# +z = anti-gravity/up.
BASE_ROTS: list[tuple[str, np.ndarray]] = [
    ("canon", np.eye(3, dtype=np.float32)),
    ("rx90", rot_x(90.0)),
    ("rx180", rot_x(180.0)),
    ("rx270", rot_x(270.0)),
    ("ry90", rot_y(90.0)),
    ("ry270", rot_y(270.0)),
]
YAW_STEPS = 12
YAW_STEP_DEG = 360.0 / YAW_STEPS
# Long-axis alignment tolerance for a DSL horizontal/vertical constraint: a
# candidate survives if its projected long axis is within this many degrees of
# the world x (horizontal) or world y (vertical) axis.
AXIS_ALIGN_TOL_DEG = 30.0


def _geodesic_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Geodesic angle (deg) between two 3x3 rotations."""
    m = np.asarray(rot_a, dtype=np.float64) @ np.asarray(rot_b, dtype=np.float64).T
    cos = (float(np.trace(m)) - 1.0) * 0.5
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def closest_base_rot(rot_ref: np.ndarray) -> tuple[str, np.ndarray]:
    """Pick the BASE_ROTS entry whose yaw-swept orientations come closest to
    ``rot_ref`` (an SE2 object keeps its current gravity-stable face down, so we
    only need to search yaw about that face)."""
    best_name = BASE_ROTS[0][0]
    best_rot = BASE_ROTS[0][1]
    best_ang = float("inf")
    for base_name, r_base in BASE_ROTS:
        for yaw_idx in range(YAW_STEPS):
            r = rot_z(yaw_idx * YAW_STEP_DEG) @ r_base
            ang = _geodesic_deg(r, rot_ref)
            if ang < best_ang:
                best_ang = ang
                best_name, best_rot = base_name, r_base
    return best_name, best_rot


def _long_axis_alignment_deg(rot: np.ndarray, local_axis_xy: np.ndarray, target_deg: float) -> float:
    """Undirected angular gap (deg, in [0, 90]) between an object's projected long
    axis under ``rot`` and the target world axis direction."""
    world = np.asarray(rot, dtype=np.float64) @ np.array(
        [float(local_axis_xy[0]), float(local_axis_xy[1]), 0.0], dtype=np.float64
    )
    ang = math.degrees(math.atan2(world[1], world[0]))
    diff = abs(ang - target_deg) % 180.0
    return min(diff, 180.0 - diff)


def build_candidate_poses(
    T_seed: np.ndarray,
    rot_current: np.ndarray,
    se3_mode: str,
    vertices_local: np.ndarray,
    axis_constraint: str | None,
) -> list[tuple[str, np.ndarray]]:
    """Generate the pruned pose-candidate set for one object.

    Default set is the RGBTrack prepose plus 6 base orientations x 12 yaws.
    Pruning, applied before rendering:

    * SE2 -> keep only the single base orientation closest to the object's
      current (gravity-stable) pose, swept over yaw, and drop the RGBTrack
      prepose (SE2 does not trust the tracked 3D rotation).
    * SE3 -> keep the full set (RGBTrack prepose is the full-SE3 candidate).
    * A DSL ``horizontal``/``vertical`` constraint then keeps only candidates
      whose long axis aligns with world x / world y within
      :data:`AXIS_ALIGN_TOL_DEG`.
    """
    translation = np.asarray(T_seed, dtype=np.float32)[:3, 3].copy()
    if str(se3_mode).upper() == "SE2":
        base_name, r_base = closest_base_rot(rot_current)
        bases = [(base_name, r_base)]
        poses: list[tuple[str, np.ndarray]] = []
    else:
        bases = BASE_ROTS
        poses = [("prepose", np.asarray(T_seed, dtype=np.float32))]
    for base_name, r_base in bases:
        for yaw_idx in range(YAW_STEPS):
            yaw = yaw_idx * YAW_STEP_DEG
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = rot_z(yaw) @ r_base
            T[:3, 3] = translation
            poses.append((f"{base_name}_yaw{int(round(yaw)):03d}", T))

    if axis_constraint in {"horizontal", "vertical"}:
        local_axis = local_main_axis_xy(vertices_local)
        target_deg = 0.0 if axis_constraint == "horizontal" else 90.0
        kept = [
            (name, T)
            for name, T in poses
            if _long_axis_alignment_deg(T[:3, :3], local_axis, target_deg) <= AXIS_ALIGN_TOL_DEG
        ]
        # Degrade rather than drop the object if nothing satisfies the constraint.
        if kept:
            poses = kept
    return poses


def _passes_stability_gate(scene: Any, obj_id: str, obj: Any, pose: np.ndarray) -> bool:
    """Stability gate for a candidate pose (best-score-first).

    TODO(se3-stability): evaluate whether ``obj`` rests stably at ``pose`` (e.g.
    centre-of-mass projection inside the contact support polygon, or a physics
    drop-settle probe) and reject unstable high-scoring SE3 candidates. Left as a
    permissive stub for now so every candidate passes and selection falls through
    to the top-scored pose.
    """
    return True


def motion_z_tilt_deg(T_candidate: np.ndarray, T_current: np.ndarray) -> float:
    moved_axis = np.asarray(
        T_candidate[:3, :3] @ T_current[:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    )
    norm = float(np.linalg.norm(moved_axis))
    if norm <= 0.0:
        raise ValueError("candidate motion has zero-length moved Z axis")
    cos_angle = float(np.clip(moved_axis[2] / norm, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_angle)))


def goal_depth_to_meters(scene: Any) -> np.ndarray:
    if getattr(scene, "goal_estimate_depth", None) is None:
        raise ValueError("scene.goal_estimate_depth is missing")
    depth = np.asarray(scene.goal_estimate_depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"goal_estimate_depth must be HxW, got {depth.shape}")
    unit = str(scene.camera_info.get("intrinsics", {}).get("depth_unit", "")).lower()
    if unit == "mm" or float(np.nanmedian(depth)) > 10.0:
        depth = depth / 1000.0
    depth[~np.isfinite(depth)] = 0.0
    depth[depth < 0.001] = 0.0
    return depth.astype(np.float32)


def goal_rgb(scene: Any) -> np.ndarray:
    rgb = getattr(scene, "goal_image", None)
    if rgb is None:
        raise ValueError("scene.goal_image is missing")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"goal_image must be HxWx3, got {rgb.shape}")
    return rgb.astype(np.uint8)


def camera_K_for_shape(scene: Any, dst_hw: tuple[int, int]) -> np.ndarray:
    if not getattr(scene, "camera_info", None):
        raise ValueError("scene.camera_info is required")
    intr = scene.camera_info.get("intrinsics")
    if intr is None:
        raise ValueError("scene.camera_info.intrinsics is required")
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    if getattr(scene, "rgb", None) is not None:
        src_hw = np.asarray(scene.rgb).shape[:2]
    elif getattr(scene, "depth", None) is not None:
        depth = np.squeeze(np.asarray(scene.depth))
        if depth.ndim != 2:
            raise ValueError(f"scene.depth must be HxW, got {depth.shape}")
        src_hw = depth.shape
    else:
        src_hw = dst_hw

    if tuple(src_hw) == tuple(dst_hw):
        return K
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    K[0, 0] *= float(dst_w) / float(src_w)
    K[0, 2] *= float(dst_w) / float(src_w)
    K[1, 1] *= float(dst_h) / float(src_h)
    K[1, 2] *= float(dst_h) / float(src_h)
    return K


def T_world_from_camera_info(scene: Any) -> np.ndarray:
    if not getattr(scene, "camera_info", None):
        raise ValueError("scene.camera_info is required")
    ext = scene.camera_info.get("extrinsics")
    if ext is None or "T_world_from_cam" not in ext:
        raise ValueError("scene.camera_info.extrinsics.T_world_from_cam is required")
    T = np.asarray(ext["T_world_from_cam"], dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"T_world_from_cam must be 4x4, got {T.shape}")
    return T


def mask_depth_mean_world_point(scene: Any, mask: np.ndarray, depth_m: np.ndarray, obj_id: str) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if mask.shape != depth_m.shape:
        raise ValueError(f"{obj_id}: mask shape {mask.shape} does not match depth {depth_m.shape}")
    K = camera_K_for_shape(scene, depth_m.shape)
    T_world_from_cam = T_world_from_camera_info(scene)
    pts_world, valid, depth_m = backproject_world(depth_m, K, T_world_from_cam)
    res = masked_world_points(pts_world, valid, depth_m, mask, declip=True)
    if res is None:
        raise RuntimeError(f"{obj_id}: goal mask has no valid depth pixels for translation fidelity check")
    pts, _, _ = res
    return pts.mean(axis=0).astype(np.float32)


def apply_translation_fidelity_check(
    scene: Any,
    obj_id: str,
    T_prepose: np.ndarray,
    goal_mask: np.ndarray,
    goal_depth_m: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    rgbtrack_translation = np.asarray(T_prepose[:3, 3], dtype=np.float32)
    depth_mean_translation = mask_depth_mean_world_point(scene, goal_mask, goal_depth_m, obj_id)
    delta_m = float(np.linalg.norm(rgbtrack_translation - depth_mean_translation))
    use_depth_mean = delta_m > RGBTRACK_TRANSLATION_FIDELITY_THRESHOLD_M

    T_checked = T_prepose.astype(np.float32).copy()
    if use_depth_mean:
        T_checked[:3, 3] = depth_mean_translation
        print(
            f"[render_pose_fix] translation fidelity fallback obj={obj_id}: "
            f"rgbtrack={rgbtrack_translation.tolist()} "
            f"depth_mean={depth_mean_translation.tolist()} "
            f"delta_m={delta_m:.4f} threshold_m={RGBTRACK_TRANSLATION_FIDELITY_THRESHOLD_M:.4f}",
            flush=True,
        )

    return T_checked, {
        "rgbtrack_translation": rgbtrack_translation.tolist(),
        "depth_mean_translation": depth_mean_translation.tolist(),
        "delta_m": delta_m,
        "threshold_m": RGBTRACK_TRANSLATION_FIDELITY_THRESHOLD_M,
        "used_depth_mean_translation": use_depth_mean,
    }


def object_instance_id(render: SceneRender, obj_id: str) -> int:
    matches = [int(obj["instance_id"]) for obj in render.metadata["objects"] if obj["object_id"] == obj_id]
    if len(matches) != 1:
        raise RuntimeError(f"{obj_id}: expected one rendered instance, got {len(matches)}")
    return matches[0]


def normalized_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if num_labels > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_area = float(areas.max()) * NORMALIZED_MASK_MIN_COMPONENT_RATIO
        keep = np.flatnonzero(areas >= min_area) + 1
        mask = np.isin(labels, keep)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((NORMALIZED_MASK_SIZE, NORMALIZED_MASK_SIZE), dtype=bool)
    crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    image = Image.fromarray(crop.astype(np.uint8) * 255)
    image = image.resize((NORMALIZED_MASK_SIZE, NORMALIZED_MASK_SIZE), Image.Resampling.NEAREST)
    return np.asarray(image) > 0


def mask_iou_normalized(render_mask: np.ndarray, goal_mask: np.ndarray) -> float:
    render_norm = normalized_mask(render_mask)
    goal_norm = normalized_mask(goal_mask)
    union = render_norm | goal_norm
    if not np.any(union):
        return 0.0
    return float(np.logical_and(render_norm, goal_norm).sum() / union.sum())


def normalized_mask_overlay(render_mask: np.ndarray, goal_mask: np.ndarray) -> Image.Image:
    render_norm = normalized_mask(render_mask)
    goal_norm = normalized_mask(goal_mask)
    image = np.full((NORMALIZED_MASK_SIZE, NORMALIZED_MASK_SIZE, 3), 255, dtype=np.uint8)
    image[goal_norm] = np.array([0, 0, 255], dtype=np.uint8)
    image[render_norm] = np.array([255, 0, 0], dtype=np.uint8)
    image[render_norm & goal_norm] = np.array([0, 0, 0], dtype=np.uint8)
    return Image.fromarray(image).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.NEAREST)


def depth_cost_mm(
    render_depth: np.ndarray, render_mask: np.ndarray, goal_depth_m: np.ndarray, goal_mask: np.ndarray
) -> float | None:
    overlap = render_mask & goal_mask & (render_depth > 0) & (goal_depth_m > 0)
    if not np.any(overlap):
        return None
    return float(np.median(np.abs(render_depth[overlap] - goal_depth_m[overlap])) * 1000.0)


def compute_spatial_color_signature(image_rgb: np.ndarray, mask: np.ndarray, grid: int = 3) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.full((grid * grid, 3), np.nan, dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    image_lab = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB)
    signature = np.full((grid * grid, 3), np.nan, dtype=np.float32)
    h = (y1 - y0 + 1) / float(grid)
    w = (x1 - x0 + 1) / float(grid)

    for i in range(grid):
        for j in range(grid):
            cy0 = int(y0 + i * h)
            cy1 = int(y0 + (i + 1) * h)
            cx0 = int(x0 + j * w)
            cx1 = int(x0 + (j + 1) * w)
            cell_mask = mask[cy0:cy1, cx0:cx1]
            cell_pixels = image_lab[cy0:cy1, cx0:cx1][cell_mask]
            if len(cell_pixels) >= 5:
                signature[i * grid + j] = cell_pixels.mean(axis=0)
    return signature


def compute_relative_color_signature(image_rgb: np.ndarray, mask: np.ndarray, grid: int = 3) -> np.ndarray:
    signature = compute_spatial_color_signature(image_rgb, mask, grid)
    valid = ~np.isnan(signature).any(axis=1)
    if int(valid.sum()) < 2:
        return signature
    return signature - signature[valid].mean(axis=0)


def relative_color_cost_for_grid(
    rendered_rgb: np.ndarray,
    rendered_mask: np.ndarray,
    goal_image_rgb: np.ndarray,
    goal_mask: np.ndarray,
    grid: int,
) -> float:
    sig_rendered = compute_relative_color_signature(rendered_rgb, rendered_mask, grid)
    sig_goal = compute_relative_color_signature(goal_image_rgb, goal_mask, grid)
    valid = ~np.isnan(sig_rendered).any(axis=1) & ~np.isnan(sig_goal).any(axis=1)
    if int(valid.sum()) < 2:
        return 1.0

    diffs = np.linalg.norm(sig_rendered[valid] - sig_goal[valid], axis=1)
    return min(float(diffs.mean() / 30.0), 1.0)


def color_cost(
    rendered_rgb: np.ndarray, rendered_mask: np.ndarray, goal_image_rgb: np.ndarray, goal_mask: np.ndarray
) -> dict[str, float]:
    c2 = relative_color_cost_for_grid(rendered_rgb, rendered_mask, goal_image_rgb, goal_mask, grid=2)
    c3 = relative_color_cost_for_grid(rendered_rgb, rendered_mask, goal_image_rgb, goal_mask, grid=3)
    return {
        "C_color_grid2": c2,
        "C_color_grid3": c3,
        "C_color": 0.5 * c2 + 0.5 * c3,
    }


def score_candidate(
    render: SceneRender,
    instance_id: int,
    goal_mask: np.ndarray,
    goal_depth_m: np.ndarray,
    goal_image_rgb: np.ndarray,
) -> dict[str, float | None]:
    render_mask = render.instance_mask == instance_id
    iou = mask_iou_normalized(render_mask, goal_mask)
    c_mask = 1.0 - iou
    c_depth_mm = depth_cost_mm(render.depth, render_mask, goal_depth_m, goal_mask)
    c_depth_norm = 1.0 if c_depth_mm is None else min(float(c_depth_mm) * DEPTH_COST_WEIGHT_PER_MM, 1.0)
    color_scores = color_cost(
        (render.rgb * 255.0).round().astype(np.uint8), render_mask, goal_image_rgb, goal_mask
    )
    c_color = color_scores["C_color"]
    c_color_weighted = c_color * COLOR_COST_WEIGHT
    return {
        "C_mask": c_mask,
        "mask_iou": iou,
        "C_depth_mm": c_depth_mm,
        "C_depth_norm": c_depth_norm,
        "C_color_grid2": color_scores["C_color_grid2"],
        "C_color_grid3": color_scores["C_color_grid3"],
        "C_color": c_color,
        "C_color_weighted": c_color_weighted,
        "C_total": c_mask + c_depth_norm + c_color_weighted,
    }


def _empty_render_tile() -> Image.Image:
    """160x160 placeholder for candidates whose render of the target object
    is empty (out of frame / fully occluded). Kept visually distinct so the
    debug sheet still reads at a glance."""
    img = Image.new("RGB", (TILE_SIZE, TILE_SIZE), (40, 40, 40))
    draw = ImageDraw.Draw(img)
    label = "EMPTY"
    bbox = draw.textbbox((0, 0), label)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text(
        ((TILE_SIZE - w) // 2, (TILE_SIZE - h) // 2),
        label,
        fill=(220, 60, 60),
    )
    return img


def _empty_score() -> dict[str, float | None]:
    """Worst-possible score so a real candidate always beats an empty one.

    Use numeric sentinels for the fields ``annotate_tile`` consumes
    unconditionally (C_mask / C_color); leave C_depth_mm as None which
    annotate_tile already handles via a "--" placeholder.
    """
    return {
        "C_mask": 1.0,
        "mask_iou": 0.0,
        "C_depth_mm": None,
        "C_depth_norm": 1.0,
        "C_color_grid2": 1.0,
        "C_color_grid3": 1.0,
        "C_color": 1.0,
        "C_color_weighted": 1.0 * COLOR_COST_WEIGHT,
        "C_total": float("inf"),
        "render_empty": True,
    }


def crop_object(render: SceneRender, instance_id: int) -> Image.Image:
    mask = render.instance_mask == instance_id
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError(f"instance {instance_id}: rendered mask is empty")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = max(x1 - x0, y1 - y0)
    side = int(math.ceil(side * (1.0 + CROP_MARGIN_RATIO)))
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    half = side // 2

    src = (render.rgb * 255.0).round().astype(np.uint8)
    crop = np.full((side, side, 3), 255, dtype=np.uint8)
    sx0 = max(0, cx - half)
    sy0 = max(0, cy - half)
    sx1 = min(src.shape[1], cx - half + side)
    sy1 = min(src.shape[0], cy - half + side)
    dx0 = sx0 - (cx - half)
    dy0 = sy0 - (cy - half)
    crop[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = src[sy0:sy1, sx0:sx1]
    return Image.fromarray(crop).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)


def annotate_tile(tile: Image.Image, score: dict[str, float | None]) -> Image.Image:
    tile = tile.copy()
    draw = ImageDraw.Draw(tile)
    cm = float(score["C_mask"])
    cd = score["C_depth_mm"]
    cd_text = "--" if cd is None else f"{float(cd):.1f}"
    cc = float(score["C_color"])
    text = f"Cm {cm:.3f}\nCd {cd_text}\nCc {cc:.3f}"
    bbox = draw.multiline_textbbox((0, 0), text, spacing=1)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = TILE_SIZE - text_w - 4
    y = 3
    draw.rectangle((x - 3, y - 2, TILE_SIZE - 1, y + text_h + 3), fill=(255, 255, 255))
    draw.multiline_text((x, y), text, fill=(0, 0, 0), spacing=1)
    return tile


def mask_debug_tile(
    render: SceneRender, instance_id: int, goal_mask: np.ndarray, score: dict[str, float | None]
) -> Image.Image:
    render_mask = render.instance_mask == instance_id
    return annotate_tile(normalized_mask_overlay(render_mask, goal_mask), score)


def make_sheet(tiles: list[Image.Image], rank_by_index: dict[int, int] | None = None) -> Image.Image:
    rank_by_index = rank_by_index or {}
    rows = math.ceil(len(tiles) / GRID_COLS)
    sheet = Image.new("RGB", (GRID_COLS * TILE_SIZE, rows * TILE_SIZE), (255, 255, 255))
    for idx, tile in enumerate(tiles):
        x = (idx % GRID_COLS) * TILE_SIZE
        y = (idx // GRID_COLS) * TILE_SIZE
        sheet.paste(tile, (x, y))
        rank = rank_by_index.get(idx)
        if rank is not None:
            draw = ImageDraw.Draw(sheet)
            color = (255, 0, 0) if rank == 1 else (0, 96, 255)
            for inset in range(4):
                draw.rectangle(
                    (x + inset, y + inset, x + TILE_SIZE - 1 - inset, y + TILE_SIZE - 1 - inset),
                    outline=color,
                )
            label = f"#{rank}"
            bbox = draw.textbbox((0, 0), label)
            label_w = bbox[2] - bbox[0]
            label_h = bbox[3] - bbox[1]
            draw.rectangle((x + 4, y + 4, x + label_w + 10, y + label_h + 8), fill=(255, 255, 255))
            draw.text((x + 7, y + 5), label, fill=color)
    return sheet


def safe_name(obj_id: str) -> str:
    return obj_id.replace("/", "_")


def render_object_candidates(
    scene: Any,
    obj_id: str,
    obj: Any,
    goal_depth_m: np.ndarray,
    goal_image_rgb: np.ndarray,
    out_dir: Path,
    *,
    se3_mode: str = "SE3",
    layout_axis_constraint: str | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    goal_mask = getattr(obj, "goal_mask", None)
    if goal_mask is None:
        raise ValueError(f"{obj_id}: missing goal_mask")
    goal_mask = np.asarray(goal_mask).astype(bool)
    if goal_mask.shape != goal_depth_m.shape:
        raise ValueError(
            f"{obj_id}: goal_mask shape {goal_mask.shape} does not match goal depth {goal_depth_m.shape}"
        )
    if not np.any(goal_mask):
        raise ValueError(f"{obj_id}: empty goal_mask")

    T_current = matrix4(getattr(obj, "any6d_original_pose", None), "any6d_original_pose", obj_id)
    T_prepose = pose_before_render_fix(obj, obj_id)
    T_candidate_seed, translation_fidelity = apply_translation_fidelity_check(
        scene,
        obj_id,
        T_prepose,
        goal_mask,
        goal_depth_m,
    )
    vertices_local = mesh_vertices(obj, obj_id)
    poses = build_candidate_poses(
        T_candidate_seed, T_current[:3, :3], se3_mode, vertices_local, layout_axis_constraint
    )

    # Object-only rendering: hide every other non-table object so a candidate is
    # scored purely on this object's own silhouette/depth/colour, never occluded
    # or occluding a sibling. This subsumes the old duplicate-goal-mask handling.
    exclude_object_ids = {
        str(other_id)
        for other_id in scene.objects
        if str(other_id) != obj_id and not is_table_object_id(str(other_id))
    }

    tiles: list[Image.Image] = []
    mask_tiles: list[Image.Image] = []
    views: list[dict[str, Any]] = []
    start = time.perf_counter()
    empty_count = 0
    for idx, (view_name, T) in enumerate(poses):
        render = render_scene(
            scene,
            pose_overrides={obj_id: T},
            exclude_object_ids=exclude_object_ids,
            collect_depth_stats=False,
        )
        instance_id = object_instance_id(render, obj_id)
        # A candidate that places obj out of frame yields zero rendered pixels;
        # record it as worst-possible instead of crashing. The all-empty case is
        # handled by the degraded fallback below.
        render_empty = not bool(np.any(render.instance_mask == instance_id))
        if render_empty:
            empty_count += 1
            score = _empty_score()
            tile_img = annotate_tile(_empty_render_tile(), score)
            mask_tile_img = annotate_tile(_empty_render_tile(), score)
        else:
            score = score_candidate(render, instance_id, goal_mask, goal_depth_m, goal_image_rgb)
            tile_img = annotate_tile(crop_object(render, instance_id), score)
            mask_tile_img = mask_debug_tile(render, instance_id, goal_mask, score)
        tiles.append(tile_img)
        mask_tiles.append(mask_tile_img)
        views.append(
            {
                "index": idx,
                "name": view_name,
                "z_tilt_deg": motion_z_tilt_deg(T, T_current),
                "render_empty": render_empty,
                **score,
            }
        )

    # Selection: rank non-empty candidates best-score-first, then walk the top-K
    # through the stability gate; take the first that passes, else the top-scored.
    ranked_views = sorted(
        (view for view in views if not view["render_empty"]),
        key=lambda view: float(view["C_total"]),
    )
    best_view: dict[str, Any] | None = None
    best_pose: np.ndarray | None = None
    stability_checked = 0
    for view in ranked_views[:TOP_K_HIGHLIGHT]:
        stability_checked += 1
        candidate_pose = poses[int(view["index"])][1]
        if _passes_stability_gate(scene, obj_id, obj, candidate_pose):
            best_view = view
            best_pose = candidate_pose
            best_view["stability_passed"] = True
            break
    if best_view is None and ranked_views:
        best_view = ranked_views[0]
        best_pose = poses[int(best_view["index"])][1]
        best_view["stability_passed"] = False

    degraded_fallback: dict[str, Any] | None = None
    if best_view is None or best_pose is None:
        # No candidate produced a usable render (e.g. a very thin object whose
        # silhouette renders empty from every view). Degrade to the pre-render-fix
        # pose rather than aborting the scene.
        pose_source = (
            "v2_rgb_track_pose"
            if getattr(obj, "v2_rgb_track_pose", None) is not None
            else "any6d_original_pose"
        )
        degraded_fallback = {
            "used": True,
            "reason": "no_nonempty_render_candidate",
            "pose_source": pose_source,
            "empty_candidates": empty_count,
            "num_candidates": len(poses),
        }
        print(
            f"[render_pose_fix] DEGRADED fallback obj={obj_id}: using {pose_source} "
            f"({empty_count}/{len(poses)} empty renders)",
            flush=True,
        )
        best_pose = T_prepose

    top_views = ranked_views[: min(TOP_K_HIGHLIGHT, len(ranked_views))]
    rank_by_index = {int(view["index"]): rank for rank, view in enumerate(top_views, start=1)}
    out_path = out_dir / f"{safe_name(obj_id)}_candidates.png"
    mask_debug_path = out_dir / f"{safe_name(obj_id)}_candidates_mask_debug.png"
    make_sheet(tiles, rank_by_index=rank_by_index).save(out_path)
    make_sheet(mask_tiles, rank_by_index=rank_by_index).save(mask_debug_path)
    summary = {
        "object_id": obj_id,
        "output": str(out_path),
        "mask_debug_output": str(mask_debug_path),
        "num_views": len(tiles),
        "tile_size": TILE_SIZE,
        "grid_cols": GRID_COLS,
        "top_k_highlight": TOP_K_HIGHLIGHT,
        "se3_mode": str(se3_mode).upper(),
        "starts_off_table": bool(getattr(obj, "starts_off_table", False)),
        "layout_axis_constraint": layout_axis_constraint,
        "translation_fidelity": translation_fidelity,
        "num_nonempty_views": len(ranked_views),
        "num_empty_views": empty_count,
        "stability_candidates_checked": stability_checked,
        "elapsed_s": time.perf_counter() - start,
        "best_view": best_view,
        "top_views": top_views,
        "views": views,
        "degraded_fallback": degraded_fallback,
    }
    return summary, best_pose


def save_best_pick(scene: Any, pose_overrides: dict[str, np.ndarray], out_dir: Path) -> Path:
    render = render_scene(scene, pose_overrides=pose_overrides, collect_depth_stats=False)
    out_path = out_dir / "best_pick.png"
    Image.fromarray((render.rgb * 255.0).round().astype(np.uint8)).save(out_path)
    return out_path


def run(scene: Any, folder: str | Path) -> dict[str, np.ndarray]:
    out_dir = Path(folder).expanduser().resolve() / "debug_render"
    out_dir.mkdir(parents=True, exist_ok=True)
    return _run_render_pose_fix(scene, out_dir, scene_pkl=None)


def _run_render_pose_fix(scene: Any, out_dir: Path, scene_pkl: str | None) -> dict[str, np.ndarray]:
    goal_depth_m = goal_depth_to_meters(scene)
    goal_image_rgb = goal_rgb(scene)
    layout_axis_constraints = load_layout_axis_constraints(out_dir.parent)
    se3_modes = load_object_se3_modes(out_dir.parent)

    summaries = []
    best_pose_overrides: dict[str, np.ndarray] = {}
    resolved_modes: dict[str, str] = {}
    for obj_id_raw, obj in scene.objects.items():
        obj_id = str(obj_id_raw)
        if is_table_object_id(obj_id) or getattr(obj, "mask", None) is None:
            continue
        # SE2/SE3 gates the candidate set. The starts_off_table -> force-SE3 override is
        # currently disabled (see FORCE_SE3_WHEN_OFF_TABLE): the current support graph's
        # false positives were promoting clean SE2 objects to the full 73-candidate set.
        se3_mode = se3_modes.get(obj_id, DEFAULT_SE3_MODE)
        if FORCE_SE3_WHEN_OFF_TABLE and bool(getattr(obj, "starts_off_table", False)):
            se3_mode = "SE3"
        resolved_modes[obj_id] = se3_mode
        summary, best_pose = render_object_candidates(
            scene,
            obj_id,
            obj,
            goal_depth_m,
            goal_image_rgb,
            out_dir,
            se3_mode=se3_mode,
            layout_axis_constraint=layout_axis_constraints.get(obj_id),
        )
        summaries.append(summary)
        best_pose_overrides[obj_id] = best_pose

    best_pick_path = save_best_pick(scene, best_pose_overrides, out_dir)
    payload = {
        "scene_pkl": scene_pkl,
        "best_pick": str(best_pick_path),
        "depth_cost_weight_per_mm": DEPTH_COST_WEIGHT_PER_MM,
        "color_cost_weight": COLOR_COST_WEIGHT,
        "rgbtrack_translation_fidelity_threshold_m": RGBTRACK_TRANSLATION_FIDELITY_THRESHOLD_M,
        "layout_axis_constraints": layout_axis_constraints,
        "se3_modes": resolved_modes,
        "objects": summaries,
    }
    with (out_dir / "pose_candidate_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return best_pose_overrides
