"""Shared streamline v2 artifact paths and completion helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from organize_it.modules.layout_dsl import DSL_NAME, PREVIEW_POSES_NAME, render_layout_preview
from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.utils import TA_Real_Scene

from .perception import load_perception_artifact


PKL_NAME = "ta_real_scene.pkl"
REFERENCE_ASSIGNMENT_NAME = "reference_mask_assignment.json"
STEP_F_REFERENCE_ASSIGNMENT_DIR = "step_F_reference_assignment"
DOF_FILLED_NAME = "filled_layout_dsl.json"
# Step I (render_fix + dof_fill) writes its unrefined, fill-only DSL to
# STEP_I_DOF_FILL_RAW_DIR; Step J (layout optimization / relax) writes its refined
# DSL + summary + top-down + render to STEP_J_LAYOUT_OPT_DIR (where Step P1 reads
# the refined DSL). STEP_I_DOF_FILLING_DIR is the legacy combined dir, still used
# by the vlm_only / vlm_with_goal ablation pipelines.
STEP_I_DOF_FILL_RAW_DIR = "step_I_dof_fill"
STEP_J_LAYOUT_OPT_DIR = "step_J_layout_optimization"
STEP_P2_LAYOUT_FEEDBACK_DIR = "step_P2_layout_feedback"
STEP_I_DOF_FILLING_DIR = "step_I_dof_filling"
DOF_FILLED_UNREFINED_NAME = "filled_layout_dsl_unrefined.json"
FILLED_LAYOUT_RENDER_NAME = "filled_layout_render.png"
FILLED_LAYOUT_POSES_NAME = "filled_layout_poses.json"
LAYOUT_REFINE_SUMMARY_NAME = "layout_refine_summary.json"
OPTIMIZED_RELATIONAL_DSL_NAME = "optimized_relational_dsl.json"
OPTIMIZED_TOPDOWN_NAME = "optimized_topdown.png"
CURRENT_SUPPORT_GRAPH_NAME = "current_support_graph.json"
CURRENT_SUPPORT_VIS_NAME = "current_segmentation_colorful.png"
SUPPORT_GRAPH_NAME = "support_graph.json"
STEP_E_GOAL_SEG_DIR = "step_E_goal_seg"
GOAL_SEGMENTATION_NAME = "goal_segmentation.png"
STEP_B_CURRENT_PERCEPTION_DIR = "step_B_current_perception"
CURRENT_SEGMENTATION_NAME = "current_segmentation.png"
CURRENT_TABLE_SEGMENTATION_NAME = "current_table_segmentation.png"
STEP_D_DSL_DIR = "step_D_dsl_construct"
STEP_G_GOAL_DEPTH_ALIGN_DIR = "step_G_goal_depth_align"
GOAL_DEPTH_NAME = "goal_depth.npz"
GOAL_DEPTH_REPORT_NAME = "report.json"
GOAL_DEPTH_DEBUG_NAME = "debug.png"
LAYOUT_BBOXES_NAME = "layout_bboxes.json"


def _image_is_decodable(path: Path) -> bool:
    import cv2

    if not path.exists() or path.stat().st_size == 0:
        return False
    return cv2.imread(str(path), cv2.IMREAD_COLOR) is not None


def _mask_archive_has_items(folder: Path, artifact: dict) -> bool:
    items = list(artifact.get("items", []))
    if not items:
        return False
    masks_path = folder / str(artifact.get("item_masks", ""))
    if not masks_path.exists():
        return False
    masks = np.load(str(masks_path))
    for item in items:
        key = str(item.get("mask_key", ""))
        if key not in masks:
            return False
        if not np.asarray(masks[key]).astype(bool).any():
            return False
    return True


def _table_mask_done(folder: Path, artifact: dict) -> bool:
    path = folder / str(artifact.get("table_mask", ""))
    if not path.exists():
        return False
    return np.asarray(np.load(str(path))).astype(bool).any()


def _masked_object_ids(scene: TA_Real_Scene) -> list[str]:
    object_ids = []
    for obj_id, obj in sorted(scene.objects.items(), key=lambda item: str(item[0])):
        obj_id = str(obj_id)
        if is_table_object_id(obj_id):
            continue
        mask = getattr(obj, "mask", None)
        if mask is None:
            continue
        if not np.asarray(mask).astype(bool).any():
            continue
        object_ids.append(obj_id)
    return object_ids


def _scene_ready_for_layout_dsl(scene: TA_Real_Scene) -> bool:
    if not scene.handling_flags.get("sam3", False):
        return False
    if getattr(scene, "rgb", None) is None:
        return False
    return bool(_masked_object_ids(scene))


def _load_table_size_m(scene_dir: Path) -> tuple[float, float]:
    path = scene_dir / "tabletop_area.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    size = data.get("size")
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError(f"{path} must contain size: [length_m, width_m]")
    return float(size[0]), float(size[1])


def _maybe_render_layout_preview(scene: TA_Real_Scene, scene_dir: Path, out_dir: Path) -> None:
    scene_dir = Path(scene_dir)
    out_dir = Path(out_dir)
    if not (scene_dir / "tabletop_area.json").is_file():
        return
    if not (scene_dir / DSL_NAME).is_file():
        return
    for obj_id in _masked_object_ids(scene):
        mesh = getattr(scene.objects[obj_id], "any6d_scaled_mesh", None)
        if not isinstance(mesh, dict) or "vertices" not in mesh:
            return
    dsl = json.loads((scene_dir / DSL_NAME).read_text(encoding="utf-8"))
    render_layout_preview(
        scene,
        dsl,
        out_dir,
        table_size_m=_load_table_size_m(scene_dir),
    )


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _json_file_ok(path: Path, required_keys: set[str]) -> bool:
    if not path.is_file():
        return False
    try:
        data = _load_json(path)
    except Exception:
        return False
    return required_keys.issubset(set(data))


def _filled_layout_refined_ok(path: Path) -> bool:
    if not _json_file_ok(path, {"version", "method", "constraints", "layout_refine"}):
        return False
    data = _load_json(path)
    refine = data.get("layout_refine")
    # "degraded" == the optimizer kept its best-effort layout instead of aborting
    # the scene; it is a completed (if imperfect) Step I result, so it counts as
    # finished. The offline verifier is the referee for whether it is usable.
    return isinstance(refine, dict) and refine.get("status") in {"clean", "degraded"}


def _support_graph_file_ok(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, list):
        return False
    for item in data:
        if not isinstance(item, list) or len(item) != 2:
            return False
        if not all(isinstance(value, str) and value for value in item):
            return False
    return True


def _export_support_graph_from_dsl(dsl: dict, out_path: Path) -> list[list[str]]:
    constraints = dsl.get("constraints")
    if not isinstance(constraints, list):
        raise ValueError(f"{DSL_NAME} must contain constraints list")
    edges: list[list[str]] = []
    seen: set[tuple[str, str]] = set()
    for relation in constraints:
        if not isinstance(relation, dict) or relation.get("type") != "on_top_of":
            continue
        upper = str(relation["object"])
        lower = str(relation["anchor"])
        edge = (upper, lower)
        if edge in seen:
            continue
        seen.add(edge)
        edges.append([upper, lower])
    out_path.write_text(json.dumps(edges, indent=2, ensure_ascii=False), encoding="utf-8")
    return edges


def _goal_perception_dir(folder: Path) -> Path:
    return Path(folder) / STEP_E_GOAL_SEG_DIR


def _current_perception_dir(folder: Path) -> Path:
    return Path(folder) / STEP_B_CURRENT_PERCEPTION_DIR


def _load_current_perception_artifact(folder: Path) -> dict:
    return load_perception_artifact(_current_perception_dir(folder), "current")


def _load_goal_perception_artifact(folder: Path) -> dict:
    return load_perception_artifact(_goal_perception_dir(folder), "goal")


def _dsl_debug_dir(folder: Path) -> Path:
    return Path(folder) / STEP_D_DSL_DIR


def _goal_depth_dir(folder: Path) -> Path:
    return Path(folder) / STEP_G_GOAL_DEPTH_ALIGN_DIR


def _reference_assignment_dir(folder: Path) -> Path:
    return Path(folder) / STEP_F_REFERENCE_ASSIGNMENT_DIR


def _layout_bboxes_path(folder: Path) -> Path:
    return _reference_assignment_dir(folder) / LAYOUT_BBOXES_NAME


def _dof_filling_dir(folder: Path) -> Path:
    return Path(folder) / STEP_I_DOF_FILLING_DIR


def _dof_fill_raw_dir(folder: Path) -> Path:
    return Path(folder) / STEP_I_DOF_FILL_RAW_DIR


def _raw_filled_layout_path(folder: Path) -> Path:
    return _dof_fill_raw_dir(folder) / DOF_FILLED_UNREFINED_NAME


def _layout_opt_dir(folder: Path) -> Path:
    return Path(folder) / STEP_J_LAYOUT_OPT_DIR


def _refined_layout_path(folder: Path) -> Path:
    return _layout_opt_dir(folder) / DOF_FILLED_NAME


def _layout_feedback_dir(folder: Path) -> Path:
    return Path(folder) / STEP_P2_LAYOUT_FEEDBACK_DIR


def _read_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _resize_bool_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if mask.shape == tuple(shape):
        return mask
    height, width = shape
    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def _resize_rgb(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(image)
    if image.shape[:2] == tuple(shape):
        return image
    height, width = shape
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def _resize_float_image(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.shape == tuple(shape):
        return image
    height, width = shape
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _scene_image_shape(scene: TA_Real_Scene) -> tuple[int, int]:
    if scene.rgb is not None:
        return tuple(np.asarray(scene.rgb).shape[:2])
    if scene.depth is not None:
        depth = np.squeeze(np.asarray(scene.depth))
        if depth.ndim != 2:
            raise ValueError(f"scene.depth must be HxW, got {depth.shape}")
        return tuple(depth.shape)
    raise ValueError("scene.rgb or scene.depth is required")


def _scene_item_mask_union(scene: TA_Real_Scene, shape: tuple[int, int]) -> np.ndarray:
    union = np.zeros(shape, dtype=bool)
    for object_id, obj in scene.objects.items():
        if is_table_object_id(object_id):
            continue
        mask = getattr(obj, "mask", None)
        if mask is None:
            continue
        union |= _resize_bool_mask(mask, shape)
    return union


def _artifact_item_mask_union(folder: Path, artifact: dict, shape: tuple[int, int]) -> np.ndarray:
    masks = np.load(str(folder / artifact["item_masks"]))
    union = np.zeros(shape, dtype=bool)
    for item in artifact["items"]:
        union |= _resize_bool_mask(masks[str(item["mask_key"])], shape)
    return union


def _goal_masks_by_id(folder: Path, artifact: dict) -> dict[str, tuple[np.ndarray, int]]:
    masks = np.load(str(folder / artifact["item_masks"]))
    out: dict[str, tuple[np.ndarray, int]] = {}
    for index, item in enumerate(artifact["items"], start=1):
        goal_id = str(item["mask_id"])
        mask_key = str(item["mask_key"])
        if mask_key not in masks:
            raise ValueError(f"{artifact['item_masks']} missing mask key {mask_key}")
        raw_goal_mask_id = int(goal_id) if goal_id.isdigit() else index
        out[goal_id] = (np.asarray(masks[mask_key]).astype(bool), raw_goal_mask_id)
    return out


def _depth_vis_rgb(depth_mm: np.ndarray, min_mm: float = 50.0, max_mm: float = 5000.0) -> np.ndarray:
    depth = np.clip(np.asarray(depth_mm, dtype=np.float32), min_mm, max_mm)
    norm = (depth - min_mm) / (max_mm - min_mm + 1e-8)
    gray = (norm * 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def _mask_vis_rgb(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask).astype(bool).astype(np.uint8) * 255
    return cv2.cvtColor(m, cv2.COLOR_GRAY2RGB)


def _write_layout_bboxes(scene_dir: Path) -> None:
    poses_path = _dsl_debug_dir(scene_dir) / PREVIEW_POSES_NAME
    data = _load_json(poses_path)
    objects = data.get("objects")
    if not isinstance(objects, dict) or not objects:
        raise ValueError(f"{poses_path} must contain non-empty objects")

    table_length_m, table_width_m = _load_table_size_m(scene_dir)
    bboxes = {}
    for object_id, row in objects.items():
        if not isinstance(row, dict):
            raise ValueError(f"{poses_path}: object {object_id} must be an object")
        local_width_m = float(row["width"]) * table_length_m * 0.5
        local_height_m = float(row["height"]) * table_width_m * 0.5
        theta = math.radians(float(row["rotation"]))
        c = abs(math.cos(theta))
        s = abs(math.sin(theta))
        bboxes[str(object_id)] = {
            "center_x": float(row["x"]) * table_length_m * 0.5,
            "center_y": float(row["y"]) * table_width_m * 0.5,
            "width": local_width_m * c + local_height_m * s,
            "height": local_width_m * s + local_height_m * c,
        }
    _reference_assignment_dir(scene_dir).mkdir(parents=True, exist_ok=True)
    _write_json(
        _layout_bboxes_path(scene_dir),
        {
            "version": 1,
            "coordinate": "table_xy_m",
            "objects": bboxes,
        },
    )


def _mask_box(mask: np.ndarray) -> list[int] | None:
    yy, xx = np.where(np.asarray(mask).astype(bool))
    if yy.size == 0:
        return None
    return [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]


def _layout_preview_object_ids(folder: Path, scene: TA_Real_Scene) -> list[str]:
    poses_path = _dsl_debug_dir(folder) / PREVIEW_POSES_NAME
    if poses_path.is_file():
        data = _load_json(poses_path)
        objects = data.get("objects")
        if not isinstance(objects, dict) or not objects:
            raise ValueError(f"{poses_path} must contain non-empty objects")
        return sorted(map(str, objects))
    return _masked_object_ids(scene)
