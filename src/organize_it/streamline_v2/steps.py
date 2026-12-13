"""Sequential simulation stages with ground-truth observation masks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from organize_it.modules.layout_dsl import (
    DSL_NAME,
    PREVIEW_NAME,
    PREVIEW_POSES_NAME,
    infer_layout_dsl,
    validate_layout_dsl,
)
from organize_it.modules.pure_vlm_mask_assignment import (
    ASSIGNMENT_NAME as PURE_VLM_ASSIGNMENT_NAME,
    infer_pure_vlm_assignment,
)
from organize_it.modules.depth_anything import DepthAnythingEstimator
from organize_it.modules.goal_depth_matching import (
    _build_K_from_camera_info,
    _scale_intrinsics,
    _solve_depth_affine_by_table_z0,
)
from organize_it.modules.point_cloud_scene_builder import build_point_cloud_scene
from organize_it.modules.sam3 import _save_segmentation_visualization
from organize_it.modules.table_mask_utils import build_table_mask
from organize_it.modules.utils import (
    TA_Real_Object,
    TA_Real_Scene,
    load_depth_pkl,
    load_ta_real_scene,
    save_ta_real_scene,
)
from organize_it.procedure.base import Procedure
from organize_it.procedure.gt_seg_helpers import (
    gt_instances,
    write_json,
)
from organize_it.procedure.step1_get_goal import Step1GetGoal
from organize_it.procedure.utils import files_exist, load_ta_real_scene_if_exists, require_files

from .artifacts import (
    CURRENT_SEGMENTATION_NAME,
    CURRENT_SUPPORT_GRAPH_NAME,
    CURRENT_SUPPORT_VIS_NAME,
    CURRENT_TABLE_SEGMENTATION_NAME,
    FILLED_LAYOUT_RENDER_NAME,
    GOAL_DEPTH_DEBUG_NAME,
    GOAL_DEPTH_NAME,
    GOAL_DEPTH_REPORT_NAME,
    GOAL_SEGMENTATION_NAME,
    LAYOUT_REFINE_SUMMARY_NAME,
    PKL_NAME,
    REFERENCE_ASSIGNMENT_NAME,
    STEP_B_CURRENT_PERCEPTION_DIR,
    SUPPORT_GRAPH_NAME,
    _artifact_item_mask_union,
    _current_perception_dir,
    _depth_vis_rgb,
    _dsl_debug_dir,
    _export_support_graph_from_dsl,
    _filled_layout_refined_ok,
    _goal_depth_dir,
    _goal_masks_by_id,
    _goal_perception_dir,
    _image_is_decodable,
    _json_file_ok,
    _layout_bboxes_path,
    _layout_opt_dir,
    _layout_preview_object_ids,
    _load_current_perception_artifact,
    _load_goal_perception_artifact,
    _load_json,
    _mask_archive_has_items,
    _mask_box,
    _mask_vis_rgb,
    _masked_object_ids,
    _maybe_render_layout_preview,
    _raw_filled_layout_path,
    _read_rgb,
    _reference_assignment_dir,
    _refined_layout_path,
    _resize_bool_mask,
    _resize_float_image,
    _resize_rgb,
    _scene_image_shape,
    _scene_item_mask_union,
    _scene_ready_for_layout_dsl,
    _support_graph_file_ok,
    _table_mask_done,
    _write_json,
    _write_layout_bboxes,
)
from .gt_label_assign import assign_gt_object_ids
from .layout_dof_filling import (
    _layout_objects_have_matrix,
    _layout_objects_have_v2_dof,
    _object_local_center,
    _world_center_from_pose,
    run_dof_fill,
    run_layout_optimization,
)
from .perception import run_tabletop_rgb_perception


class StepAGoalImageGeneration(Procedure):
    """Step A: generate goal.png, plan.txt, and objects.txt."""

    def __init__(self) -> None:
        self._impl = Step1GetGoal()

    def ready_to_start(self, folder: Path) -> bool:
        return self._impl.ready_to_start(folder)

    def is_finished(self, folder: Path) -> bool:
        return self._impl.is_finished(folder)

    def run(self, folder: Path) -> None:
        self._impl.run(folder)


class StepBCurrentPerception(Procedure):
    """Step B GT-seg variant: use PyBullet instance masks as real object masks."""

    required_files = [
        "current.png",
        "current_depth.pkl",
        "current_intrinsics.yaml",
        "current_extrinsics.yaml",
        "current_pybullet_segmentation.npy",
        "extract_meta.json",
    ]

    def ready_to_start(self, folder: Path) -> bool:
        return Path(folder).is_dir() and files_exist(Path(folder), self.required_files)

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        if scene is None:
            return False
        try:
            artifact = _load_current_perception_artifact(folder)
        except Exception:
            return False
        current_dir = _current_perception_dir(folder)
        if not _image_is_decodable(current_dir / str(artifact.get("labeled_image", ""))):
            return False
        if not _image_is_decodable(folder / CURRENT_TABLE_SEGMENTATION_NAME):
            return False
        if not _table_mask_done(current_dir, artifact):
            return False
        if not _mask_archive_has_items(current_dir, artifact):
            return False
        if not scene.handling_flags.get("sam3", False):
            return False
        if not scene.handling_flags.get("point_cloud_scene_builder", False):
            return False
        current_table_mask = getattr(scene, "current_table_mask", None)
        if current_table_mask is None or not np.asarray(current_table_mask).astype(bool).any():
            return False
        for obj_id, obj in scene.objects.items():
            if getattr(obj, "mask", None) is None:
                return False
            rv = getattr(obj, "real_voxels", None)
            if rv is None or getattr(rv, "size", 0) == 0:
                return False
        return True

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        require_files(folder, self.required_files)
        current_dir = _current_perception_dir(folder)
        current_dir.mkdir(parents=True, exist_ok=True)

        image_rgb = _read_rgb(folder / "current.png")
        depth = load_depth_pkl(str(folder / "current_depth.pkl"))
        seg = np.load(str(folder / "current_pybullet_segmentation.npy"))
        if seg.shape != image_rgb.shape[:2]:
            raise ValueError(
                f"GT segmentation shape {seg.shape} does not match current.png {image_rgb.shape[:2]}"
            )
        depth_shape = np.squeeze(np.asarray(depth)).shape
        if depth_shape != image_rgb.shape[:2]:
            raise ValueError(f"Depth shape {depth_shape} does not match current.png {image_rgb.shape[:2]}")

        rows = gt_instances(folder, seg)
        messy_path = folder / "messy.json"
        messy = _load_json(messy_path) if messy_path.is_file() else None
        label_assignments = assign_gt_object_ids(rows, messy=messy)
        masks: dict[str, np.ndarray] = {}
        viz_items: dict[str, dict] = {}
        items: list[dict] = []
        scene = TA_Real_Scene(rgb=image_rgb, depth=depth)
        for index, row in enumerate(rows, start=1):
            instance_id = int(row["instance_id"])
            label_assignment = label_assignments[instance_id]
            object_id = str(label_assignment["object_id"])
            mask = (seg == instance_id).astype(bool)
            if not mask.any():
                raise RuntimeError(f"GT mask for instance {instance_id} is empty")
            mask_key = f"mask_{index:04d}"
            masks[mask_key] = mask
            viz_items[object_id] = {"mask": mask}
            item = {
                "mask_id": object_id,
                "mask_key": mask_key,
                "label": str(row["semantic_label"]),
                "score": 1.0,
                "box": _mask_box(mask),
                "pixel_area": int(mask.sum()),
                "gt_instance_id": instance_id,
                "default_object_id": str(label_assignment["default_object_id"]),
                "matched_keyword": label_assignment["matched_keyword"],
            }
            items.append(item)
            obj = TA_Real_Object(obj_id=object_id, mask=mask)
            obj.add_meta(
                "streamline_v2_gt_segmentation",
                {
                    "instance_id": instance_id,
                    "semantic_label": str(row["semantic_label"]),
                    "pixel_area": int(mask.sum()),
                    "default_object_id": str(label_assignment["default_object_id"]),
                    "matched_keyword": label_assignment["matched_keyword"],
                    "metadata": row.get("metadata", {}),
                },
            )
            scene.add_object(obj)

        _save_segmentation_visualization(
            image_rgb,
            viz_items,
            str(current_dir / CURRENT_SEGMENTATION_NAME),
        )
        shutil.move(str(current_dir / CURRENT_SEGMENTATION_NAME), str(folder / CURRENT_SEGMENTATION_NAME))

        table_mask = build_table_mask(
            image_rgb=image_rgb,
            save_path=str(current_dir),
            depth=np.squeeze(np.asarray(depth, dtype=np.float32)),
            table_save_name="current_table",
            clean_save_name="current_table_mask_clean.png",
        ).astype(bool)
        if not table_mask.any():
            raise RuntimeError("GT current perception produced an empty current table mask")
        np.save(str(current_dir / "current_table_mask.npy"), table_mask)
        table_vis = current_dir / CURRENT_TABLE_SEGMENTATION_NAME
        if not table_vis.is_file():
            raise FileNotFoundError(table_vis)
        shutil.move(str(table_vis), str(folder / CURRENT_TABLE_SEGMENTATION_NAME))

        np.savez_compressed(str(current_dir / "current_item_masks.npz"), **masks)
        write_json(
            current_dir / "current_prompt_expansion.json",
            {
                "source": "gt_segmentation",
                "filtered_vlm_prompts": sorted({str(row["semantic_label"]) for row in rows}),
            },
        )
        artifact = {
            "version": 1,
            "prefix": "current",
            "source": "gt_segmentation",
            "image": "current.png",
            "labeled_image": f"../{CURRENT_SEGMENTATION_NAME}",
            "table_mask": "current_table_mask.npy",
            "item_masks": "current_item_masks.npz",
            "gt_label_assignments": {
                str(instance_id): {
                    "object_id": str(row["object_id"]),
                    "default_object_id": str(row["default_object_id"]),
                    "matched_keyword": row["matched_keyword"],
                }
                for instance_id, row in sorted(label_assignments.items())
            },
            "items": items,
        }
        _write_json(current_dir / "current_perception.json", artifact)

        scene.current_table_mask = table_mask
        scene.camera_info["current_perception_v2"] = {
            "source": "gt_segmentation",
            "artifact": f"{STEP_B_CURRENT_PERCEPTION_DIR}/current_perception.json",
            "table_mask": f"{STEP_B_CURRENT_PERCEPTION_DIR}/current_table_mask.npy",
            "item_masks": f"{STEP_B_CURRENT_PERCEPTION_DIR}/current_item_masks.npz",
            "labeled_image": CURRENT_SEGMENTATION_NAME,
            "table_labeled_image": CURRENT_TABLE_SEGMENTATION_NAME,
        }
        scene.camera_info["current_perception_source"] = "gt_segmentation"
        scene.set_handling_flag("sam3", True)
        build_point_cloud_scene(
            scene,
            intrinsics_path=str(folder / "current_intrinsics.yaml"),
            extrinsics_path=str(folder / "current_extrinsics.yaml"),
            save_path=str(folder),
            declip_depth=False,
        )
        save_ta_real_scene(scene, str(folder / PKL_NAME))


class StepCRecGen(Procedure):
    def ready_to_start(self, folder: Path) -> bool:
        return StepBCurrentPerception().is_finished(folder)

    def is_finished(self, folder: Path) -> bool:
        scene = load_ta_real_scene(str(folder / PKL_NAME))
        return bool(scene.handling_flags.get("voxel_completion"))

    def run(self, folder: Path) -> None:
        from organize_it.modules.reconstruction import reconstruct

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        reconstruct(scene)
        save_ta_real_scene(scene, str(folder / PKL_NAME))


class StepDVlmDslConstruction(Procedure):
    """Step D: infer layout_dsl.json from current labeled masks and goal.png."""

    required_files = ["goal.png", PKL_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        if not folder.is_dir() or not files_exist(folder, self.required_files):
            return False
        if not _image_is_decodable(folder / "goal.png"):
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        return scene is not None and _scene_ready_for_layout_dsl(scene)

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        if not files_exist(folder, [DSL_NAME]):
            return False
        if not _support_graph_file_ok(folder / SUPPORT_GRAPH_NAME):
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        if scene is None or not _scene_ready_for_layout_dsl(scene):
            return False
        try:
            dsl = json.loads((folder / DSL_NAME).read_text(encoding="utf-8"))
        except Exception:
            return False
        return validate_layout_dsl(_masked_object_ids(scene), dsl).get("ok") is True

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        require_files(folder, self.required_files)
        if not _image_is_decodable(folder / "goal.png"):
            raise ValueError(f"goal.png is missing or not decodable: {folder / 'goal.png'}")
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        if scene is None:
            raise FileNotFoundError(folder / PKL_NAME)
        if not _scene_ready_for_layout_dsl(scene):
            raise ValueError("scene is missing current RGB, current masks, or sam3 flag")
        dsl_path = folder / DSL_NAME
        if dsl_path.is_file():
            try:
                dsl = json.loads(dsl_path.read_text(encoding="utf-8"))
            except Exception:
                dsl = None
            if (
                isinstance(dsl, dict)
                and validate_layout_dsl(_masked_object_ids(scene), dsl).get("ok") is True
            ):
                _export_support_graph_from_dsl(dsl, folder / SUPPORT_GRAPH_NAME)
                return
        infer_layout_dsl(
            scene,
            folder / "goal.png",
            _dsl_debug_dir(folder),
            dsl_path=folder / DSL_NAME,
        )
        dsl = json.loads((folder / DSL_NAME).read_text(encoding="utf-8"))
        _export_support_graph_from_dsl(dsl, folder / SUPPORT_GRAPH_NAME)


class StepFPre1LayoutPreview(Procedure):
    """Step F_pre1: render layout preview and export metric layout bboxes."""

    required_files = [PKL_NAME, DSL_NAME, "tabletop_area.json"]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepCRecGen().is_finished(folder)
            and StepDVlmDslConstruction().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            _image_is_decodable(_dsl_debug_dir(folder) / PREVIEW_NAME)
            and _json_file_ok(_dsl_debug_dir(folder) / PREVIEW_POSES_NAME, {"objects"})
            and _json_file_ok(_layout_bboxes_path(folder), {"version", "coordinate", "objects"})
        )

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step F_pre1 inputs are not ready")
        scene = load_ta_real_scene(str(folder / PKL_NAME))
        _maybe_render_layout_preview(scene, folder, _dsl_debug_dir(folder))
        _write_layout_bboxes(folder)
        if not self.is_finished(folder):
            raise RuntimeError("Step F_pre1 failed to render layout preview")


class StepEGoalPerception(Procedure):
    """Step E: shared RGB perception on goal.png."""

    def ready_to_start(self, folder: Path) -> bool:
        return Path(folder).is_dir() and files_exist(Path(folder), ["goal.png"])

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        try:
            artifact = _load_goal_perception_artifact(folder)
        except Exception:
            return False
        if not _image_is_decodable(folder / GOAL_SEGMENTATION_NAME):
            return False
        if not _table_mask_done(_goal_perception_dir(folder), artifact):
            return False
        return _mask_archive_has_items(_goal_perception_dir(folder), artifact)

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        require_files(folder, ["goal.png"])
        goal_dir = _goal_perception_dir(folder)
        goal_dir.mkdir(parents=True, exist_ok=True)
        artifact = run_tabletop_rgb_perception(
            image_path=folder / "goal.png",
            folder=goal_dir,
            prefix="goal",
            prompt_seed_path=folder / "objects.txt",
            view_name="goal",
        )
        local_labeled = goal_dir / str(artifact["labeled_image"])
        top_labeled = folder / GOAL_SEGMENTATION_NAME
        shutil.move(str(local_labeled), str(top_labeled))
        artifact["labeled_image"] = f"../{GOAL_SEGMENTATION_NAME}"
        (goal_dir / "goal_perception.json").write_text(
            json.dumps(artifact, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


class StepFReferenceMaskAssignment(Procedure):
    """Step F: pure VLM assignment from layout preview to goal masks."""

    required_files = [PKL_NAME, DSL_NAME, "goal.png"]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        if not folder.is_dir() or not files_exist(folder, self.required_files):
            return False
        if not _image_is_decodable(folder / "goal.png"):
            return False
        if not (_goal_perception_dir(folder) / "goal_perception.json").is_file():
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        if scene is None:
            return False
        if not StepDVlmDslConstruction().is_finished(folder):
            return False
        if not StepEGoalPerception().is_finished(folder):
            return False
        if not StepFPre1LayoutPreview().is_finished(folder):
            return False
        return StepGGoalDepthMatching().is_finished(folder)

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        out_dir = _reference_assignment_dir(folder)
        if not _json_file_ok(out_dir / PURE_VLM_ASSIGNMENT_NAME, {"version", "method", "assignments"}):
            return False
        if not _json_file_ok(folder / REFERENCE_ASSIGNMENT_NAME, {"version", "method", "assignments"}):
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        if scene is None:
            return False
        try:
            target_shape = _scene_image_shape(scene)
        except Exception:
            return False
        goal_table_mask = getattr(scene, "goal_table_mask", None)
        if goal_table_mask is None or np.asarray(goal_table_mask).shape != target_shape:
            return False
        if not np.asarray(goal_table_mask).astype(bool).any():
            return False
        goal_image = getattr(scene, "goal_image", None)
        if goal_image is None or np.asarray(goal_image).shape[:2] != target_shape:
            return False
        goal_depth = getattr(scene, "goal_estimate_depth", None)
        if goal_depth is None:
            return False
        goal_depth = np.asarray(goal_depth, dtype=np.float32)
        if goal_depth.shape != target_shape:
            return False
        if not bool((np.isfinite(goal_depth) & (goal_depth > 0)).any()):
            return False
        for object_id in _layout_preview_object_ids(folder, scene):
            if object_id not in scene.objects:
                return False
            goal_mask = getattr(scene.objects[object_id], "goal_mask", None)
            if goal_mask is None or np.asarray(goal_mask).shape != target_shape:
                return False
            if not np.asarray(goal_mask).astype(bool).any():
                return False
            if getattr(scene.objects[object_id], "raw_goal_mask_id", None) is None:
                return False
        return True

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step F inputs are not ready")

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        out_dir = _reference_assignment_dir(folder)
        goal_dir = _goal_perception_dir(folder)
        goal = _load_goal_perception_artifact(folder)
        goal_rgb = _read_rgb(folder / "goal.png")
        with np.load(str(_goal_depth_dir(folder) / GOAL_DEPTH_NAME)) as depth_data:
            goal_depth_mm = np.asarray(depth_data["goal_depth_mm"], dtype=np.float32)
        if goal_depth_mm.shape != goal_rgb.shape[:2]:
            raise ValueError(
                f"goal depth shape {goal_depth_mm.shape} does not match goal image {goal_rgb.shape[:2]}"
            )
        dsl = _load_json(folder / DSL_NAME)
        object_ids = _layout_preview_object_ids(folder, scene)
        target_shape = _scene_image_shape(scene)

        result = infer_pure_vlm_assignment(
            layout_preview_path=_dsl_debug_dir(folder) / PREVIEW_NAME,
            layout_dsl=dsl,
            object_ids=object_ids,
            goal_rgb=goal_rgb,
            goal_artifact=goal,
            goal_artifact_dir=goal_dir,
            out_dir=out_dir,
            current_rgb=scene.rgb,
            current_masks_by_object_id={
                object_id: np.asarray(scene.objects[object_id].mask).astype(bool) for object_id in object_ids
            },
        )
        masks_by_id = _goal_masks_by_id(goal_dir, goal)
        for object_id, row in result["assignments"].items():
            goal_mask_id = str(row["goal_mask_id"])
            if goal_mask_id not in masks_by_id:
                raise ValueError(f"assigned goal mask id not found in Step E artifact: {goal_mask_id}")
            goal_mask, raw_goal_mask_id = masks_by_id[goal_mask_id]
            scene.objects[object_id].goal_mask = _resize_bool_mask(goal_mask, target_shape)
            scene.objects[object_id].raw_goal_mask_id = int(raw_goal_mask_id)
            scene.objects[object_id].add_meta(
                "streamline_v2_reference_mask_assignment",
                {
                    "method": "pure_vlm_layout_preview_to_goal_masks",
                    "goal_display_mask_id": str(row["goal_display_mask_id"]),
                    "se3_display_label": str(row.get("se3_display_label") or row["goal_display_mask_id"]),
                    "goal_mask_id": goal_mask_id,
                    "raw_goal_mask_id": int(raw_goal_mask_id),
                },
            )
        goal_table_mask = np.load(str(goal_dir / goal["table_mask"])).astype(bool)
        if goal_table_mask.shape != goal_rgb.shape[:2]:
            raise ValueError(
                f"goal table mask shape {goal_table_mask.shape} does not match goal image {goal_rgb.shape[:2]}"
            )
        scene.goal_table_mask = _resize_bool_mask(goal_table_mask, target_shape)
        scene.goal_image = _resize_rgb(goal_rgb, target_shape)
        scene.goal_estimate_depth = _resize_float_image(goal_depth_mm, target_shape)
        save_ta_real_scene(scene, str(folder / PKL_NAME))
        _write_json(folder / REFERENCE_ASSIGNMENT_NAME, result)


class StepGGoalDepthMatching(Procedure):
    """Step G: estimate goal depth and align it to the current table plane."""

    required_files = ["goal.png", PKL_NAME]
    min_table_pixels = 200
    min_depth_mm = 50.0
    max_depth_mm = 5000.0

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        if not folder.is_dir() or not files_exist(folder, self.required_files):
            return False
        if not _image_is_decodable(folder / "goal.png"):
            return False
        if not StepBCurrentPerception().is_finished(folder):
            return False
        return StepEGoalPerception().is_finished(folder)

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        out_dir = _goal_depth_dir(folder)
        depth_path = out_dir / GOAL_DEPTH_NAME
        if not depth_path.is_file():
            return False
        if not (out_dir / GOAL_DEPTH_REPORT_NAME).is_file():
            return False
        if not _image_is_decodable(out_dir / GOAL_DEPTH_DEBUG_NAME):
            return False
        goal = cv2.imread(str(folder / "goal.png"), cv2.IMREAD_COLOR)
        if goal is None:
            return False
        try:
            with np.load(str(depth_path)) as data:
                if "goal_depth_mm" not in data:
                    return False
                depth = np.asarray(data["goal_depth_mm"], dtype=np.float32)
        except Exception:
            return False
        if depth.shape != goal.shape[:2]:
            return False
        valid = np.isfinite(depth) & (depth > 0)
        return bool(valid.any())

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step G inputs are not ready")

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        goal_rgb = _read_rgb(folder / "goal.png")
        goal_shape = goal_rgb.shape[:2]

        current_table_mask = getattr(scene, "current_table_mask", None)
        if current_table_mask is None:
            raise ValueError("scene.current_table_mask is required")
        current_table_mask = np.asarray(current_table_mask).astype(bool)
        if current_table_mask.ndim != 2 or not current_table_mask.any():
            raise ValueError(
                f"scene.current_table_mask must be a non-empty HxW mask, got {current_table_mask.shape}"
            )

        goal_dir = _goal_perception_dir(folder)
        goal_artifact = _load_goal_perception_artifact(folder)
        goal_table_mask = np.load(str(goal_dir / goal_artifact["table_mask"])).astype(bool)
        if goal_table_mask.shape != goal_shape:
            raise ValueError(
                f"goal table mask shape {goal_table_mask.shape} does not match goal image {goal_shape}"
            )

        current_item_masks = _scene_item_mask_union(scene, current_table_mask.shape)
        goal_item_masks = _artifact_item_mask_union(goal_dir, goal_artifact, goal_shape)
        current_surface = current_table_mask & ~current_item_masks
        goal_surface = goal_table_mask & ~goal_item_masks
        current_surface_goal_shape = _resize_bool_mask(current_surface, goal_shape)
        alignment_mask = current_surface_goal_shape & goal_surface
        if int(alignment_mask.sum()) < int(self.min_table_pixels):
            raise RuntimeError(
                "Too few table-surface intersection pixels for goal depth alignment: "
                f"intersection={int(alignment_mask.sum())}, "
                f"current_surface={int(current_surface_goal_shape.sum())}, "
                f"goal_surface={int(goal_surface.sum())}, "
                f"min_pixels={int(self.min_table_pixels)}"
            )

        if not scene.camera_info:
            raise ValueError("scene.camera_info is required")
        K_base = _build_K_from_camera_info(scene.camera_info)
        if scene.rgb is not None:
            intr_src_hw = np.asarray(scene.rgb).shape[:2]
        elif scene.depth is not None:
            depth = np.squeeze(np.asarray(scene.depth))
            if depth.ndim != 2:
                raise ValueError(f"scene.depth must be HxW, got {depth.shape}")
            intr_src_hw = depth.shape
        else:
            raise ValueError("scene.rgb or scene.depth is required for camera intrinsics scaling")
        K_goal = _scale_intrinsics(K_base, intr_src_hw, goal_shape)

        pred_mm = DepthAnythingEstimator()(goal_rgb, camera_intrinsics=K_goal).astype(np.float32)
        if pred_mm.shape != goal_shape:
            raise ValueError(
                f"predicted goal depth shape {pred_mm.shape} does not match goal image {goal_shape}"
            )
        pred_m = pred_mm / 1000.0

        ext = scene.camera_info.get("extrinsics")
        if ext is None or "T_world_from_cam" not in ext:
            raise ValueError("scene.camera_info.extrinsics.T_world_from_cam required")
        T_world_from_cam = np.asarray(ext["T_world_from_cam"], dtype=np.float32)
        if T_world_from_cam.shape != (4, 4):
            raise ValueError(f"T_world_from_cam must be 4x4, got {T_world_from_cam.shape}")

        affine_a, affine_b_m, z_report = _solve_depth_affine_by_table_z0(
            depth_pred_m=pred_m,
            table_mask=alignment_mask,
            K=K_goal,
            T_world_from_cam=T_world_from_cam,
        )
        aligned_m = (float(affine_a) * pred_m + float(affine_b_m)).astype(np.float32)
        goal_depth_mm = np.clip(
            aligned_m * 1000.0,
            float(self.min_depth_mm),
            float(self.max_depth_mm),
        ).astype(np.float32)

        out_dir = _goal_depth_dir(folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(out_dir / GOAL_DEPTH_NAME), goal_depth_mm=goal_depth_mm)
        _write_json(
            out_dir / GOAL_DEPTH_REPORT_NAME,
            {
                "version": 1,
                "model": "d_aligned = a * d_pred + b",
                "depth_unit": "mm",
                "affine_a": float(affine_a),
                "affine_b_m": float(affine_b_m),
                "affine_b_mm": float(affine_b_m * 1000.0),
                "goal_image_shape": list(goal_shape),
                "current_table_mask_shape": list(current_table_mask.shape),
                "current_table_pixels": int(current_table_mask.sum()),
                "current_item_pixels": int(current_item_masks.sum()),
                "current_surface_pixels": int(current_surface_goal_shape.sum()),
                "goal_table_pixels": int(goal_table_mask.sum()),
                "goal_item_pixels": int(goal_item_masks.sum()),
                "goal_surface_pixels": int(goal_surface.sum()),
                "alignment_pixels": int(alignment_mask.sum()),
                "z0_metrics_m": z_report,
            },
        )

        debug = np.vstack(
            [
                np.hstack([goal_rgb, _depth_vis_rgb(goal_depth_mm, self.min_depth_mm, self.max_depth_mm)]),
                np.hstack([_mask_vis_rgb(goal_surface), _mask_vis_rgb(alignment_mask)]),
            ]
        )
        cv2.imwrite(str(out_dir / GOAL_DEPTH_DEBUG_NAME), cv2.cvtColor(debug, cv2.COLOR_RGB2BGR))


def _goal_intrinsics_matrix(scene: TA_Real_Scene, goal_shape: tuple[int, int]) -> np.ndarray:
    if not scene.camera_info:
        raise ValueError("scene.camera_info is required")
    K_base = _build_K_from_camera_info(scene.camera_info)
    if scene.rgb is not None:
        src_hw = np.asarray(scene.rgb).shape[:2]
    elif scene.depth is not None:
        depth = np.squeeze(np.asarray(scene.depth))
        if depth.ndim != 2:
            raise ValueError(f"scene.depth must be HxW, got {depth.shape}")
        src_hw = depth.shape
    else:
        raise ValueError("scene.rgb or scene.depth is required for camera intrinsics scaling")
    return _scale_intrinsics(K_base, src_hw, goal_shape).astype(np.float32)


def _world_from_opencv_camera(scene: TA_Real_Scene) -> np.ndarray:
    ext = scene.camera_info.get("extrinsics") if scene.camera_info else None
    if ext is None or "T_world_from_cam" not in ext:
        raise ValueError("scene.camera_info.extrinsics.T_world_from_cam required")
    T_world_from_our_cam = np.asarray(ext["T_world_from_cam"], dtype=np.float32)
    if T_world_from_our_cam.shape != (4, 4):
        raise ValueError(f"T_world_from_cam must be 4x4, got {T_world_from_our_cam.shape}")
    T_our_cam_from_opencv = np.eye(4, dtype=np.float32)
    T_our_cam_from_opencv[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return T_world_from_our_cam @ T_our_cam_from_opencv


class StepHRgbTrackPrePose(Procedure):
    """Step H: run RGBTrack goal registration and write per-object v2_rgb_track_pose."""

    required_files = [PKL_NAME, REFERENCE_ASSIGNMENT_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepFReferenceMaskAssignment().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        if not StepFReferenceMaskAssignment().is_finished(folder):
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        return scene is not None and _layout_objects_have_matrix(scene, folder, "v2_rgb_track_pose")

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step H inputs are not ready")

        from organize_it.modules.registration import register

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        object_ids = _layout_preview_object_ids(folder, scene)
        K = _goal_intrinsics_matrix(scene, scene.goal_image.shape[:2])
        poses = register(scene, object_ids, K, folder)
        T_world_from_cv_cam = _world_from_opencv_camera(scene)

        for object_id in object_ids:
            pose = poses.get(object_id)
            if pose is None:
                raise RuntimeError(f"RGBTrack result missing pose for {object_id}")
            pose_cv = np.asarray(pose, dtype=np.float32)
            if pose_cv.shape != (4, 4):
                raise RuntimeError(f"RGBTrack pose for {object_id} must be 4x4, got {pose_cv.shape}")
            pose_world = T_world_from_cv_cam @ pose_cv
            scene.objects[object_id].v2_rgb_track_pose = pose_world.tolist()
            scene.objects[object_id].add_meta(
                "streamline_v2_rgbtrack",
                {
                    "via": "streamline_v2",
                    "source": "RGBTrack",
                    "pose_opencv_cam": pose_cv.tolist(),
                    "T_world_from_opencv_cam": T_world_from_cv_cam.tolist(),
                    "v2_rgb_track_pose": pose_world.tolist(),
                },
            )

        for object_id in object_ids:
            value = getattr(scene.objects[object_id], "v2_rgb_track_pose", None)
            if value is None or np.asarray(value).shape != (4, 4):
                raise RuntimeError(f"Object '{object_id}' missing v2_rgb_track_pose after Step H RGBTrack")
        save_ta_real_scene(scene, str(folder / PKL_NAME))


def _apply_current_support_flags(scene: TA_Real_Scene, folder: Path) -> None:
    edges = _load_json(Path(folder) / CURRENT_SUPPORT_GRAPH_NAME)
    if not isinstance(edges, list):
        raise ValueError(f"{CURRENT_SUPPORT_GRAPH_NAME} must contain a list")
    off_table = set()
    for item in edges:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"{CURRENT_SUPPORT_GRAPH_NAME} entries must be [upper, lower], got {item!r}")
        upper, lower = item
        if not isinstance(upper, str) or not isinstance(lower, str):
            raise ValueError(f"{CURRENT_SUPPORT_GRAPH_NAME} entries must contain string object ids")
        off_table.add(upper)
    for object_id, obj in scene.objects.items():
        obj.starts_off_table = str(object_id) in off_table


class StepIPre0CurrentSupportGraph(Procedure):
    """Step I_pre0: build the current support graph from the current segmentation.

    Feeds Step I (render_fix): objects stacked on/in another in the current scene
    are flagged ``starts_off_table`` and forced through the full SE3 candidate set.
    Its ``current_support_graph.json`` is also consumed later by Step P1's teleport
    dependency planner.
    """

    required_files = [PKL_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepBCurrentPerception().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        if not StepBCurrentPerception().is_finished(folder):
            return False
        if not _support_graph_file_ok(folder / CURRENT_SUPPORT_GRAPH_NAME):
            return False
        if not _image_is_decodable(folder / CURRENT_SUPPORT_VIS_NAME):
            return False
        return True

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step I_pre0 inputs are not ready")
        from organize_it.modules.support_graph import build_current_support_graph

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        force = not _image_is_decodable(folder / CURRENT_SUPPORT_VIS_NAME)
        build_current_support_graph(
            scene,
            folder,
            image_name=CURRENT_SUPPORT_VIS_NAME,
            graph_name=CURRENT_SUPPORT_GRAPH_NAME,
            force=force,
        )


class StepIRenderFixDofFilling(Procedure):
    """Step I: render fix (per-object goal rotation) then fill the metric-DSL DOF.

    Two responsibilities only:

    1. **render_fix** -- for every object, pick a goal rotation by rendering pose
       candidates and scoring against the goal image. The candidate set is gated by
       the SE2/SE3 verdict from Step after_F (SE2 sweeps yaw around the object's
       current gravity-stable face; SE3 keeps the full tilt set) and by any DSL
       horizontal/vertical axis constraint. Writes ``pose_after_render_fix`` /
       ``v2_position`` / ``v2_rotation`` and the ``debug_render`` sheets.
    2. **dof_fill** -- fill the metric DSL degrees of freedom from those poses and
       persist the *unrefined* fill-only DSL for Step J.

    The collision/table-edge layout optimization now lives in Step J.
    """

    required_files = [PKL_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepHRgbTrackPrePose().is_finished(folder)
            and StepAfterFSe3Detection().is_finished(folder)
            and StepIPre0CurrentSupportGraph().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        if not StepHRgbTrackPrePose().is_finished(folder):
            return False
        if not StepAfterFSe3Detection().is_finished(folder):
            return False
        if not StepIPre0CurrentSupportGraph().is_finished(folder):
            return False
        # render_fix output (drawn at the RGBTrack position with the chosen rotation).
        if not _json_file_ok(folder / "debug_render" / "pose_candidate_summary.json", {"objects"}):
            return False
        # dof_fill output: the unrefined, fill-only DSL that Step J relaxes.
        if not _json_file_ok(_raw_filled_layout_path(folder), {"constraints"}):
            return False
        # render_fix sets pose_after_render_fix (and v2_rotation). The full 3D
        # v2_position DOF is completed by Step J's _apply_filled_layout, so the
        # v2_dof gate lives on Step J, not here.
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        return scene is not None and _layout_objects_have_matrix(scene, folder, "pose_after_render_fix")

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step I inputs are not ready")
        from organize_it.modules.render_pose_fix import run as run_render_pose_fix

        scene = load_ta_real_scene(str(folder / PKL_NAME))
        _apply_current_support_flags(scene, folder)
        render_poses = run_render_pose_fix(scene, folder)
        for object_id in _layout_preview_object_ids(folder, scene):
            pose = render_poses.get(object_id)
            if pose is None:
                raise RuntimeError(f"Object '{object_id}' missing render pose fix result")
            pose = np.asarray(pose, dtype=np.float32)
            if pose.shape != (4, 4):
                raise RuntimeError(f"Object '{object_id}' invalid render pose fix shape: {pose.shape}")
            local_center = _object_local_center(scene.objects[object_id], object_id)
            world_center = _world_center_from_pose(pose, local_center)
            v2_position = world_center[:2]
            scene.objects[object_id].pose_after_render_fix = pose.tolist()
            scene.objects[object_id].v2_position = v2_position.tolist()
            scene.objects[object_id].v2_rotation = pose[:3, :3].tolist()
            scene.objects[object_id].add_meta(
                "streamline_v2_render_pose_fix",
                {
                    "pose_after_render_fix": pose.tolist(),
                    "render_fix_center_xy": v2_position.tolist(),
                    "world_center": world_center.tolist(),
                    "v2_rotation": pose[:3, :3].tolist(),
                    "local_center": local_center.tolist(),
                    "formula": "candidate selected by render score, SE2/SE3-gated, from v2_rgb_track_pose",
                },
            )
        run_dof_fill(scene, folder)
        save_ta_real_scene(scene, str(folder / PKL_NAME))


class StepJLayoutOptimization(Procedure):
    """Step J: layout optimization.

    Reads Step I's unrefined fill-only DSL and relaxes it -- collisions and the
    table edge solved together as one XY optimization over the mesh-goal and
    PCA-squared real-partial-cloud fields. Writes the refined DSL (where Step P1
    reads it), the goal transform ``v2_real_pt_transform``, the relaxed relational
    DSL, the top-down debug image, and the filled-layout render, and applies the
    layout to the scene.
    """

    required_files = [PKL_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepIRenderFixDofFilling().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        if not StepIRenderFixDofFilling().is_finished(folder):
            return False
        if not _filled_layout_refined_ok(_refined_layout_path(folder)):
            return False
        # The relax solver's summary reports "steps" (not "iterations").
        if not _json_file_ok(
            _layout_opt_dir(folder) / LAYOUT_REFINE_SUMMARY_NAME, {"version", "status", "steps"}
        ):
            return False
        if not _image_is_decodable(_layout_opt_dir(folder) / FILLED_LAYOUT_RENDER_NAME):
            return False
        scene = load_ta_real_scene_if_exists(folder, PKL_NAME)
        return (
            scene is not None
            and _layout_objects_have_v2_dof(scene, folder)
            and _layout_objects_have_matrix(scene, folder, "v2_real_pt_transform")
        )

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step J inputs are not ready")
        scene = load_ta_real_scene(str(folder / PKL_NAME))
        run_layout_optimization(scene, folder)
        save_ta_real_scene(scene, str(folder / PKL_NAME))


class StepP1Teleport(Procedure):
    """Step P1: teleport the scene to its goal layout and, best-effort, fine-tune it.

    One simulation, two stages:

    * **placement** -> ``teleport.mp4`` + ``our_result.png`` and the executed RGB-D
      + per-object masks (``debug_p1/``).
    * **refine** (best-effort) -> re-perceives that placement, measures per-constraint
      completion deviation, and corrects alignment for every object that needs it --
      nudges off-line leaves onto their line AND rotates mis-oriented objects to their
      ``align_axis`` target (both budget-free) -- re-placing them in the SAME video ->
      ``teleport_and_refine.mp4`` + ``our_result_after_fix.png`` +
      ``step_P2_layout_feedback/`` reports. A clean placement skips the refine
      outputs. Perception-only: the fine-tune reads the observed RGB-D + masks, never
      ground-truth sim poses. See :mod:`organize_it.streamline_v2.layout_feedback`.
    """

    required_files = [
        "scene.json",
        PKL_NAME,
        "current_intrinsics.yaml",
        "current_extrinsics.yaml",
    ]
    video_name = "teleport.mp4"
    result_name = "our_result.png"

    def ready_to_start(self, folder: Path) -> bool:
        folder = Path(folder)
        return (
            folder.is_dir()
            and files_exist(folder, self.required_files)
            and StepJLayoutOptimization().is_finished(folder)
        )

    def is_finished(self, folder: Path) -> bool:
        folder = Path(folder)
        video_path = folder / self.video_name
        return (
            StepJLayoutOptimization().is_finished(folder)
            and (folder / "RESULT_VERIFIED").is_file()
            and video_path.exists()
            and video_path.stat().st_size > 0
            and _image_is_decodable(folder / self.result_name)
        )

    def run(self, folder: Path) -> None:
        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step P1 inputs are not ready")
        from organize_it import progress
        from organize_it.modules.teleport_video import build_v0703_plan, run as run_teleport

        from .layout_feedback import finalize_feedback, plan_refine_nudges

        plan = build_v0703_plan(folder)
        moves = [{"name": s["obj_id"], "kind": s["kind"]} for s in plan]
        progress.update(ready="moves", stage="Simulating moves", moves=moves)
        run_teleport(
            folder,
            plan_override=plan,
            result_image_path=folder / self.result_name,
            refine_fn=plan_refine_nudges,
        )
        finalize_feedback(folder)  # after-detection + feedback summary (best-effort)
        if not self.is_finished(folder):
            raise RuntimeError("Step P1 ran but outputs are incomplete")


class StepAfterFSe3Detection(Procedure):
    """Step after_F: VLM classifies each object's current->goal transform as SE2 or SE3.

    Runs after Step F, before Step H. It feeds the Step F
    before/after assignment debug image to vlm.codex, resolves the numeric-label
    verdicts onto our English object ids via ``reference_mask_assignment.json``,
    and stores the resolved classification as ``se3_detection.json`` (schema
    ``{objects_result: {object_id: {mode, source, reason}}, raw: <vlm json>}``)
    inside the step_F folder. Step I (render_pose_fix) reads the per-object modes
    to gate its pose-candidate set. See
    :mod:`organize_it.streamline_v2.se3_detection` for the actual logic.
    """

    required_files = [REFERENCE_ASSIGNMENT_NAME]

    def ready_to_start(self, folder: Path) -> bool:
        from .se3_detection import debug_image_path

        folder = Path(folder)
        return (
            folder.is_dir()
            and StepFReferenceMaskAssignment().is_finished(folder)
            and _image_is_decodable(debug_image_path(folder))
        )

    def is_finished(self, folder: Path) -> bool:
        from .se3_detection import output_path

        return _json_file_ok(output_path(Path(folder)), {"objects_result", "raw"})

    def run(self, folder: Path) -> None:
        from .se3_detection import detect_se3

        folder = Path(folder)
        if not self.ready_to_start(folder):
            raise RuntimeError("Step after_F inputs are not ready")
        detect_se3(folder)
        if not self.is_finished(folder):
            raise RuntimeError("Step after_F ran but outputs are incomplete")
