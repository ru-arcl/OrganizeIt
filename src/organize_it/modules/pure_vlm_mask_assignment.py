"""Pure VLM reference-mask assignment from layout preview to goal masks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.sam3 import (
    _color_map,
    _ensure_hw_mask,
    _save_segmentation_visualization,
    draw_segmentation_labels,
)
from organize_it.modules.vlm import codex


PROMPT_NAME = "pure_vlm_assignment_prompt.txt"
RESPONSE_NAME = "pure_vlm_assignment_response.txt"
ASSIGNMENT_NAME = "reference_mask_assignment.json"
GOAL_LABELS_NAME = "goal_segmentation_numbered.png"
GOAL_LABEL_MAP_NAME = "goal_display_mask_map.json"
VALIDATION_NAME = "pure_vlm_assignment_validation.json"
DEBUG_PAIR_NAME = "current_goal_assignment_debug.png"


def _index_suffix(idx: int) -> str:
    """Spreadsheet-style letter suffix: 0->A, 1->B, ... 25->Z, 26->AA."""
    letters = ""
    idx += 1
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return letters


def _compute_se3_display_labels(assignments: dict[str, str]) -> dict[str, str]:
    """Per-object display labels, suffixed A/B/... when several objects share a mask.

    ``assignments`` maps ``object_id -> goal_display_mask_id`` (string). An object
    that is the sole owner of a goal display mask id keeps the plain id (``"1"``);
    when several objects map to the same id they become ``"1A"``, ``"1B"``, ... in
    object order. These are the labels drawn on the LEFT (current) side of the
    assignment debug image so the SE2/SE3 VLM can classify each physical item
    separately even when they collapse onto one goal region.
    """
    groups: dict[str, list[str]] = {}
    for object_id, mask_label in assignments.items():
        groups.setdefault(str(mask_label), []).append(object_id)
    labels: dict[str, str] = {}
    for mask_label, members in groups.items():
        if len(members) == 1:
            labels[members[0]] = str(mask_label)
        else:
            for idx, object_id in enumerate(members):
                labels[object_id] = f"{mask_label}{_index_suffix(idx)}"
    return labels


def _base_display_label(label: str) -> str:
    """Numeric goal-mask id underlying a display label (``"1A" -> "1"``)."""
    match = re.match(r"(\d+)", str(label))
    return match.group(1) if match else str(label)


def infer_pure_vlm_assignment(
    *,
    layout_preview_path: str | Path,
    layout_dsl: dict[str, Any],
    object_ids: list[str],
    goal_rgb: np.ndarray,
    goal_artifact: dict[str, Any],
    goal_artifact_dir: str | Path,
    out_dir: str | Path,
    current_rgb: np.ndarray | None = None,
    current_masks_by_object_id: dict[str, np.ndarray] | None = None,
    reasoning_effort: str = "low",
    timeout: float = 420,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layout_preview = Path(layout_preview_path)
    if not layout_preview.is_file():
        raise FileNotFoundError(layout_preview)
    if not object_ids:
        raise ValueError("object_ids is empty")

    masks_by_label = render_goal_mask_labels(
        goal_rgb=goal_rgb,
        goal_artifact=goal_artifact,
        goal_artifact_dir=Path(goal_artifact_dir),
        out_dir=out,
    )
    prompt = build_pure_vlm_assignment_prompt(
        object_ids=object_ids,
        goal_mask_labels=sorted(masks_by_label, key=int),
        layout_dsl=layout_dsl,
    )
    (out / PROMPT_NAME).write_text(prompt, encoding="utf-8")
    raw = codex(
        prompt,
        [str(layout_preview), str(out / GOAL_LABELS_NAME)],
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    (out / RESPONSE_NAME).write_text(raw, encoding="utf-8")

    assignments = parse_assignment_response(raw)
    validation = validate_assignment(assignments, object_ids, set(masks_by_label))
    (out / VALIDATION_NAME).write_text(
        json.dumps(validation, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if validation["ok"] is not True:
        raise ValueError(validation["error"])

    se3_labels = _compute_se3_display_labels(assignments)
    result = {
        "version": 1,
        "method": "pure_vlm_layout_preview_to_goal_masks",
        "layout_preview": str(layout_preview),
        "goal_mask_labels": GOAL_LABELS_NAME,
        "goal_display_mask_map": GOAL_LABEL_MAP_NAME,
        "prompt": PROMPT_NAME,
        "response": RESPONSE_NAME,
        "object_ids": object_ids,
        "goal_display_mask_ids": sorted(masks_by_label, key=int),
        "assignments": {
            object_id: {
                "goal_display_mask_id": str(mask_label),
                "se3_display_label": se3_labels[object_id],
                "goal_mask_id": str(masks_by_label[str(mask_label)]["goal_mask_id"]),
                "raw_goal_mask_id": int(masks_by_label[str(mask_label)]["raw_goal_mask_id"]),
            }
            for object_id, mask_label in assignments.items()
        },
    }
    (out / ASSIGNMENT_NAME).write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if current_rgb is not None and current_masks_by_object_id is not None:
        write_assignment_pair_debug(
            current_rgb=current_rgb,
            current_masks_by_object_id=current_masks_by_object_id,
            goal_rgb=goal_rgb,
            goal_artifact=goal_artifact,
            goal_artifact_dir=Path(goal_artifact_dir),
            goal_label_map=masks_by_label,
            assignment=result,
            out_path=out / DEBUG_PAIR_NAME,
        )
    return result


def render_goal_mask_labels(
    *,
    goal_rgb: np.ndarray,
    goal_artifact: dict[str, Any],
    goal_artifact_dir: Path,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    goal_rgb = _ensure_rgb(goal_rgb)
    goal_artifact_dir = Path(goal_artifact_dir)
    masks = np.load(str(goal_artifact_dir / str(goal_artifact["item_masks"])))
    viz_items: dict[str, dict[str, Any]] = {}
    label_map: dict[str, dict[str, Any]] = {}

    display_id = 1
    for index, item in enumerate(goal_artifact.get("items", []), start=1):
        goal_mask_id = str(item["mask_id"])
        if is_table_object_id(goal_mask_id):
            continue
        mask_key = str(item["mask_key"])
        if mask_key not in masks:
            raise ValueError(f"{goal_artifact['item_masks']} missing mask key {mask_key}")
        mask = np.asarray(masks[mask_key]).astype(bool)
        if not mask.any():
            raise ValueError(f"goal mask {goal_mask_id} is empty")
        label = str(display_id)
        raw_goal_mask_id = int(goal_mask_id) if goal_mask_id.isdigit() else index
        viz_items[label] = {"mask": mask}
        label_map[label] = {
            "goal_mask_id": goal_mask_id,
            "raw_goal_mask_id": raw_goal_mask_id,
            "mask_key": mask_key,
            "pixel_area": int(mask.sum()),
        }
        display_id += 1

    if not label_map:
        raise RuntimeError("goal artifact contains no usable item masks")
    _save_segmentation_visualization(goal_rgb, viz_items, str(out_dir / GOAL_LABELS_NAME))
    (out_dir / GOAL_LABEL_MAP_NAME).write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return label_map


def write_assignment_pair_debug(
    *,
    current_rgb: np.ndarray,
    current_masks_by_object_id: dict[str, np.ndarray],
    goal_rgb: np.ndarray,
    goal_artifact: dict[str, Any],
    goal_artifact_dir: Path,
    goal_label_map: dict[str, dict[str, Any]],
    assignment: dict[str, Any],
    out_path: str | Path,
) -> None:
    current_rgb = _ensure_rgb(current_rgb)
    goal_rgb = _ensure_rgb(goal_rgb)
    labels = sorted(goal_label_map, key=int)
    colors = {label: color for label, color in zip(labels, _color_map(len(labels)))}

    current_items = _assignment_current_items(
        current_masks_by_object_id=current_masks_by_object_id,
        assignment=assignment,
        shape=current_rgb.shape[:2],
    )
    selected_goal_labels = {str(row["goal_display_mask_id"]) for row in assignment["assignments"].values()}
    goal_masks = _goal_masks_by_display_label(
        goal_artifact=goal_artifact,
        goal_artifact_dir=Path(goal_artifact_dir),
        goal_label_map=goal_label_map,
        shape=goal_rgb.shape[:2],
        selected_labels=selected_goal_labels,
    )

    # Current-side items may carry suffixed labels ("1A", "1B") when several
    # objects collapse onto one goal region; each shares the base goal mask color
    # so the left/right correspondence stays readable.
    left_colors = dict(colors)
    for label, _ in current_items:
        left_colors.setdefault(label, colors[_base_display_label(label)])
    left = _render_numbered_mask_items(current_rgb, current_items, left_colors)
    right = _render_numbered_masks(goal_rgb, goal_masks, colors)
    pair = _hstack_same_height(left, right)
    cv2.imwrite(str(out_path), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))


def build_pure_vlm_assignment_prompt(
    *,
    object_ids: list[str],
    goal_mask_labels: list[str],
    layout_dsl: dict[str, Any],
) -> str:
    return (
        "You will receive two images.\n\n"
        "Image 1 is a planned top-down tabletop layout. The object labels in Image 1 are real object ids. "
        "Use the layout image together with the DSL constraints below to understand each planned object's "
        "relative position, grouping, stacking, and orientation.\n\n"
        "Image 2 is the goal/reference image segmentation. Its visible masks are labeled with numeric ids. "
        "These numeric ids are only reference mask labels for this task.\n\n"
        "Task: assign every object id from Image 1 to one numeric goal mask id from Image 2. "
        "Multiple objects may point to the same numeric goal mask because the goal image can miss objects "
        "or merge several planned objects into one visible region.\n\n"
        "If Image 2 contains more masks than needed, do not overthink every extra object. "
        "Do reasonable thinking, but do not overthink. "
        "Choose the most reasonable corresponding masks for the listed Image 1 objects so the overall tabletop "
        "layout matches as well as possible. Unused Image 2 masks are allowed.\n\n"
        "Return only a JSON object mapping each object id to one numeric mask id string. "
        "Do not include Markdown, code fences, explanations, confidence scores, or extra keys.\n\n"
        f"Object ids to assign:\n{json.dumps(object_ids, indent=2, ensure_ascii=False)}\n\n"
        f"Allowed numeric goal mask ids:\n{json.dumps(goal_mask_labels, indent=2, ensure_ascii=False)}\n\n"
        f"DSL constraints for Image 1:\n{json.dumps(layout_dsl, indent=2, ensure_ascii=False)}\n\n"
        "Output schema example:\n"
        "{\n"
        '  "cup_1": "3",\n'
        '  "plate_1": "1"\n'
        "}\n"
    )


def parse_assignment_response(raw: str) -> dict[str, str]:
    data = _parse_json_object(raw)
    if "assignments" in data and isinstance(data["assignments"], dict):
        data = data["assignments"]
    assignments: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            value = value.get("goal_display_mask_id", value.get("goal_mask_id"))
        if isinstance(value, int):
            value = str(value)
        if not isinstance(value, str):
            raise ValueError(f"assignment for {key!r} must be a string or int")
        assignments[str(key)] = value.strip()
    return assignments


def validate_assignment(
    assignments: dict[str, str],
    object_ids: list[str],
    goal_mask_labels: set[str],
) -> dict[str, Any]:
    expected = set(map(str, object_ids))
    got = set(assignments)
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    invalid_masks = {
        object_id: mask_id
        for object_id, mask_id in assignments.items()
        if str(mask_id) not in goal_mask_labels
    }
    ok = not missing and not extra and not invalid_masks
    return {
        "ok": ok,
        "missing_objects": missing,
        "extra_objects": extra,
        "invalid_masks": invalid_masks,
        "error": None
        if ok
        else {
            "missing_objects": missing,
            "extra_objects": extra,
            "invalid_masks": invalid_masks,
        },
    }


def _assignment_current_items(
    *,
    current_masks_by_object_id: dict[str, np.ndarray],
    assignment: dict[str, Any],
    shape: tuple[int, int],
) -> list[tuple[str, np.ndarray]]:
    items = []
    for object_id, row in assignment["assignments"].items():
        label = str(row.get("se3_display_label") or row["goal_display_mask_id"])
        if object_id not in current_masks_by_object_id:
            raise ValueError(f"missing current mask for assigned object: {object_id}")
        mask = _ensure_hw_mask(current_masks_by_object_id[object_id], *shape).astype(bool)
        if mask.any():
            items.append((label, mask))
    return items


def _goal_masks_by_display_label(
    *,
    goal_artifact: dict[str, Any],
    goal_artifact_dir: Path,
    goal_label_map: dict[str, dict[str, Any]],
    shape: tuple[int, int],
    selected_labels: set[str],
) -> dict[str, np.ndarray]:
    masks = np.load(str(goal_artifact_dir / str(goal_artifact["item_masks"])))
    out = {}
    for label, row in sorted(goal_label_map.items(), key=lambda item: int(item[0])):
        if str(label) not in selected_labels:
            continue
        mask_key = str(row["mask_key"])
        if mask_key not in masks:
            raise ValueError(f"{goal_artifact['item_masks']} missing mask key {mask_key}")
        out[str(label)] = _ensure_hw_mask(np.asarray(masks[mask_key]).astype(bool), *shape).astype(bool)
    return out


def _render_numbered_masks(
    image_rgb: np.ndarray,
    masks_by_label: dict[str, np.ndarray],
    colors: dict[str, np.ndarray],
) -> np.ndarray:
    return _render_numbered_mask_items(
        image_rgb,
        sorted(masks_by_label.items(), key=lambda item: int(item[0])),
        colors,
    )


def _render_numbered_mask_items(
    image_rgb: np.ndarray,
    mask_items: list[tuple[str, np.ndarray]],
    colors: dict[str, np.ndarray],
) -> np.ndarray:
    overlay = image_rgb.copy().astype(np.float32)
    label_rows = []
    for label, mask in mask_items:
        color = colors[label]
        overlay[mask] = overlay[mask] * 0.5 + color * 0.5
        label_rows.append((label, mask, color))
    draw_segmentation_labels(overlay, label_rows)
    return overlay.clip(0, 255).astype(np.uint8)


def _hstack_same_height(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    height = max(left.shape[0], right.shape[0])
    left = _resize_to_height(left, height)
    right = _resize_to_height(right, height)
    return np.hstack([left, right])


def _resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    width = max(1, round(image.shape[1] * height / image.shape[0]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("VLM response must be a JSON object")
    return data


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"goal_rgb must be HxWx3, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image
