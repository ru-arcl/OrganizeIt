"""Shared RGB perception for streamline v2 current/goal images."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from organize_it.modules import prompts as prompt_module
from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.sam3 import Sam3Segmenter, draw_segmentation_labels, _save_segmentation_visualization
from organize_it.modules.segmentation_prompt_utils import (
    DEFAULT_BANNED_PROMPT_WORDS,
    expand_segmentation_prompts_with_vlm,
    filter_prompt_candidates,
)
from organize_it.modules.table_mask_utils import build_table_mask
from organize_it.modules.vlm import codex


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_prompt_seed(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _meta_payload(obj: Any, source: str) -> dict[str, Any]:
    for row in reversed(getattr(obj, "meta_data", []) or []):
        if row.get("source") == source and isinstance(row.get("payload"), dict):
            return dict(row["payload"])
    return {}


def _save_multi_mask_overlay(image_rgb: np.ndarray, scene: Any, out_path: Path) -> np.ndarray:
    img = image_rgb.copy().astype(np.float32)
    shown = []
    for obj_id, obj in scene.objects.items():
        if is_table_object_id(obj_id) or getattr(obj, "mask", None) is None:
            continue
        shown.append((str(obj_id), np.asarray(obj.mask).astype(bool)))

    labels = []
    for idx, (obj_id, mask) in enumerate(shown):
        hue = int(180 * (idx / max(1, len(shown))))
        color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        img[mask] = img[mask] * 0.5 + color * 0.5
        labels.append((obj_id, mask, color))
    if labels:
        draw_segmentation_labels(img, labels)

    out = img.clip(0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return out


def _extract_first_list_block(text: str) -> str:
    t = str(text or "").strip()
    if t.startswith("```"):
        t = t.replace("```python", "").replace("```json", "").replace("```", "").strip()
    start = t.find("[")
    end = t.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"VLM over-seg merge response has no list block: {text!r}")
    return t[start : end + 1]


def _parse_merge_groups(text: str, obj_ids: list[str]) -> list[list[str]]:
    block = _extract_first_list_block(text)
    try:
        parsed = ast.literal_eval(block)
    except Exception:
        parsed = json.loads(block)
    if not isinstance(parsed, list):
        raise ValueError(f"VLM over-seg merge response must be a list: {text!r}")

    valid = set(obj_ids)
    used: set[str] = set()
    groups: list[list[str]] = []
    for raw_group in parsed:
        if not isinstance(raw_group, list):
            raise ValueError(f"VLM over-seg merge group must be a list: {raw_group!r}")
        group = [str(x).strip() for x in raw_group if str(x).strip()]
        if len(group) < 2:
            raise ValueError(f"VLM over-seg merge group must contain at least two ids: {raw_group!r}")
        unknown = sorted(set(group) - valid)
        if unknown:
            raise ValueError(f"VLM over-seg merge returned unknown ids: {unknown}")
        repeated = sorted(set(group) & used)
        if repeated:
            raise ValueError(f"VLM over-seg merge returned ids in multiple groups: {repeated}")
        used.update(group)
        groups.append(group)
    return groups


def _parse_id_list(text: str, valid_ids: list[str]) -> list[str]:
    """Parse a flat VLM id list (e.g. ``['box_2', 'cup_1']``); ``[]`` on any failure.

    Only ids present in ``valid_ids`` survive, de-duplicated in first-seen order.
    Unlike :func:`_parse_merge_groups` this never raises — a malformed off-table
    reply should conservatively remove nothing rather than abort perception.
    """
    try:
        block = _extract_first_list_block(text)
    except ValueError:
        return []
    try:
        parsed = ast.literal_eval(block)
    except Exception:
        try:
            parsed = json.loads(block)
        except Exception:
            return []
    if not isinstance(parsed, list):
        return []
    valid = set(valid_ids)
    out: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        s = str(item).strip()
        if not s or s in seen or s not in valid:
            continue
        out.append(s)
        seen.add(s)
    return out


def _bridge_small_gaps(mask_union: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_union).astype(np.uint8) * 255
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    near = cv2.dilate(mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
    return (closed > 0) & (near > 0)


def _mask_overlap_min(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a).astype(bool)
    b = np.asarray(mask_b).astype(bool)
    inter = int((a & b).sum())
    denom = min(int(a.sum()), int(b.sum()))
    return 0.0 if denom <= 0 else float(inter / denom)


def _run_overlap_dedup(scene: Any, folder: Path, prefix: str, threshold: float = 0.7) -> None:
    events: list[dict[str, Any]] = []
    while True:
        object_ids = [
            str(obj_id)
            for obj_id, obj in scene.objects.items()
            if not is_table_object_id(str(obj_id)) and getattr(obj, "mask", None) is not None
        ]
        best: tuple[float, str, str] | None = None
        for i, obj_a in enumerate(object_ids):
            mask_a = np.asarray(scene.objects[obj_a].mask).astype(bool)
            for obj_b in object_ids[i + 1 :]:
                mask_b = np.asarray(scene.objects[obj_b].mask).astype(bool)
                overlap = _mask_overlap_min(mask_a, mask_b)
                if overlap < threshold:
                    continue
                if best is None or overlap > best[0]:
                    best = (overlap, obj_a, obj_b)

        if best is None:
            break

        overlap, obj_a, obj_b = best
        mask_a = np.asarray(scene.objects[obj_a].mask).astype(bool)
        mask_b = np.asarray(scene.objects[obj_b].mask).astype(bool)
        if int(mask_a.sum()) >= int(mask_b.sum()):
            keep_id, drop_id = obj_a, obj_b
            keep_mask, drop_mask = mask_a, mask_b
        else:
            keep_id, drop_id = obj_b, obj_a
            keep_mask, drop_mask = mask_b, mask_a

        scene.objects[keep_id].mask = keep_mask | drop_mask
        scene.objects[keep_id].add_meta(
            "overlap_dedup_after_vlm_merge",
            {"merged_from": drop_id, "overlap_min_area": float(overlap), "threshold": float(threshold)},
        )
        scene.objects.pop(drop_id, None)
        events.append(
            {
                "kept_id": keep_id,
                "merged_from": drop_id,
                "overlap_min_area": float(overlap),
                "threshold": float(threshold),
            }
        )

    if events:
        (folder / f"{prefix}_overlap_dedup.json").write_text(
            json.dumps({"events": events}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _run_vlm_overseg_merge(scene: Any, image_rgb: np.ndarray, folder: Path, prefix: str) -> None:
    obj_ids = [
        str(obj_id)
        for obj_id, obj in scene.objects.items()
        if not is_table_object_id(str(obj_id)) and getattr(obj, "mask", None) is not None
    ]
    if len(obj_ids) <= 1:
        return

    overlay = _save_multi_mask_overlay(
        image_rgb=image_rgb,
        scene=scene,
        out_path=folder / f"{prefix}_segmentation_for_vlm_merge.png",
    )
    prompt = prompt_module.OverSegmentation_Merge_PROMPT.format(instance_id_list=", ".join(obj_ids))
    response = codex(prompt, Image.fromarray(overlay))
    groups = _parse_merge_groups(response, obj_ids)
    (folder / f"{prefix}_overseg_merge.json").write_text(
        json.dumps({"raw_response": response, "groups": groups}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not groups:
        return

    for group in groups:
        candidates = []
        for obj_id in group:
            mask = np.asarray(scene.objects[obj_id].mask).astype(bool)
            candidates.append((obj_id, mask, int(mask.sum())))
        keep_id = max(candidates, key=lambda row: row[2])[0]
        union = np.zeros_like(candidates[0][1], dtype=bool)
        for _, mask, _ in candidates:
            union |= mask
        scene.objects[keep_id].mask = _bridge_small_gaps(union)
        scene.objects[keep_id].add_meta(
            "vlm_overseg_merge",
            {"group": group, "kept_id": keep_id, "merged_from": [x for x in group if x != keep_id]},
        )
        for obj_id in group:
            if obj_id != keep_id:
                scene.objects.pop(obj_id, None)

    _save_multi_mask_overlay(
        image_rgb=image_rgb,
        scene=scene,
        out_path=folder / f"{prefix}_segmentation_after_vlm_merge.png",
    )


def _run_vlm_outside_table_filter(scene: Any, image_rgb: np.ndarray, folder: Path, prefix: str) -> None:
    """Drop item masks the VLM judges to be clearly OFF the tabletop.

    Renders the labeled segmentation overlay, asks the VLM (via
    ``OutsideTable_Filter_PROMPT``) which instance ids are clearly outside the
    desk work area / not resting on the tabletop, and removes exactly those.
    Conservative by construction: ``<= 1`` candidate, a VLM error, or an
    unparseable reply all remove nothing. Uses only perception outputs (the RGB +
    SAM3 overlay) and the VLM's text reply — no ground-truth / oracle input.

    Ported from ``procedure.Step2CurrentPerception._run_llm_outside_table_filter``.
    """
    obj_ids = [
        str(obj_id)
        for obj_id, obj in scene.objects.items()
        if not is_table_object_id(str(obj_id)) and getattr(obj, "mask", None) is not None
    ]
    if len(obj_ids) <= 1:
        return

    overlay = _save_multi_mask_overlay(
        image_rgb=image_rgb,
        scene=scene,
        out_path=folder / f"{prefix}_segmentation_for_outside_table_filter.png",
    )
    prompt = prompt_module.OutsideTable_Filter_PROMPT.format(instance_id_list=", ".join(obj_ids))
    try:
        response = codex(prompt, Image.fromarray(overlay))
    except Exception as exc:  # transient VLM/transport error -> remove nothing
        print(f"[perception] outside-table filter skipped (VLM error): {exc}")
        return

    remove_ids = _parse_id_list(response, obj_ids)
    (folder / f"{prefix}_outside_table_filter.json").write_text(
        json.dumps(
            {"raw_response": response, "removed": remove_ids, "candidates": obj_ids},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if not remove_ids:
        return

    for obj_id in remove_ids:
        obj = scene.objects.get(obj_id)
        if obj is not None:
            obj.add_meta(
                "vlm_outside_table_filter",
                {"removed": True, "candidate_ids": obj_ids},
            )
        scene.objects.pop(obj_id, None)

    _save_multi_mask_overlay(
        image_rgb=image_rgb,
        scene=scene,
        out_path=folder / f"{prefix}_segmentation_after_outside_table_filter.png",
    )


def _exclude_masked_regions(scene: Any, excluded: np.ndarray) -> None:
    for obj_id, obj in list(scene.objects.items()):
        if obj.mask is None:
            continue
        mask = np.asarray(obj.mask).astype(bool)
        if mask.shape != excluded.shape:
            raise ValueError(f"{obj_id}: object and exclusion mask shapes differ")
        obj.mask = mask & ~excluded
        if not obj.mask.any():
            del scene.objects[obj_id]
            print(f"[perception] excluded fully masked object: {obj_id}")


def run_tabletop_rgb_perception(
    *,
    image_path: Path,
    folder: Path,
    prefix: str,
    prompt_seed_path: Path | None = None,
    view_name: str,
    exclusion_mask_path: Path | None = None,
) -> dict[str, Any]:
    """Segment one RGB image into table + tabletop item masks.

    The same function is used by Step B and Step E. It deliberately does not
    perform matching, depth estimation, reconstruction, or pose reasoning.
    An optional image-aligned 0/255 mask excludes white pixels from returned masks.
    """
    folder = Path(folder)
    image_path = Path(image_path)
    image_rgb = _load_rgb(image_path)
    excluded = None
    if exclusion_mask_path is not None:
        mask = cv2.imread(str(exclusion_mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != image_rgb.shape[:2] or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Expected an image-aligned 0/255 exclusion mask: {exclusion_mask_path}")
        excluded = mask > 0

    base_prompts = _load_prompt_seed(prompt_seed_path)
    vlm_prompts = expand_segmentation_prompts_with_vlm(
        image_rgb=image_rgb,
        view_name=view_name,
        bg_rgb=(124, 116, 104),
        save_json_path=folder / f"{prefix}_prompt_expansion.json",
        existing_masks=None,
        max_prompts=32,
        banned_words=DEFAULT_BANNED_PROMPT_WORDS,
    )
    prompts = filter_prompt_candidates(
        [*base_prompts, *vlm_prompts],
        max_prompts=32,
        banned_words=DEFAULT_BANNED_PROMPT_WORDS,
    )
    if "object" not in prompts:
        prompts.append("object")

    scene = Sam3Segmenter()(
        image_rgb=image_rgb,
        prompts=prompts,
        depth=None,
        save_path=str(folder),
        save_name=prefix,
    )
    if excluded is not None:
        _exclude_masked_regions(scene, excluded)
    _run_vlm_overseg_merge(scene=scene, image_rgb=image_rgb, folder=folder, prefix=prefix)
    _run_overlap_dedup(scene=scene, folder=folder, prefix=prefix)
    if excluded is not None:
        _exclude_masked_regions(scene, excluded)  # Merging can bridge across excluded pixels.
    _run_vlm_outside_table_filter(scene=scene, image_rgb=image_rgb, folder=folder, prefix=prefix)
    _save_multi_mask_overlay(image_rgb=image_rgb, scene=scene, out_path=folder / f"{prefix}_segmentation.png")

    table_mask = build_table_mask(
        image_rgb=image_rgb,
        save_path=str(folder),
        depth=None,
        table_save_name=f"{prefix}_table",
        clean_save_name=f"{prefix}_table_mask_clean.png",
    ).astype(bool)
    if excluded is not None:
        table_mask &= ~excluded
        cv2.imwrite(str(folder / f"{prefix}_table_mask_clean.png"), table_mask.astype(np.uint8) * 255)
        _save_segmentation_visualization(
            image_rgb, {"table": {"mask": table_mask}}, str(folder / f"{prefix}_table_segmentation.png")
        )
    table_mask_path = folder / f"{prefix}_table_mask.npy"
    np.save(str(table_mask_path), table_mask)

    masks: dict[str, np.ndarray] = {}
    items: list[dict[str, Any]] = []
    for obj_id, obj in sorted(scene.objects.items()):
        if is_table_object_id(obj_id):
            continue
        mask = getattr(obj, "mask", None)
        if mask is None:
            continue
        mask = np.asarray(mask).astype(bool)
        if not mask.any():
            continue
        mask_key = f"mask_{len(items) + 1:04d}"
        masks[mask_key] = mask
        meta = _meta_payload(obj, "sam3")
        box = meta.get("box")
        if excluded is not None:
            y, x = np.nonzero(mask)
            box = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
        items.append(
            {
                "mask_id": str(obj_id),
                "mask_key": mask_key,
                "label": str(meta.get("label") or obj_id),
                "score": float(meta.get("score", 0.0)),
                "box": box,
                "pixel_area": int(mask.sum()),
            }
        )

    if not items:
        raise RuntimeError(f"{prefix} perception found no tabletop item masks")
    if not table_mask.any():
        raise RuntimeError(f"{prefix} perception found an empty table mask")

    masks_path = folder / f"{prefix}_item_masks.npz"
    np.savez_compressed(str(masks_path), **masks)
    artifact = {
        "version": 1,
        "prefix": prefix,
        "image": image_path.name,
        "labeled_image": f"{prefix}_segmentation.png",
        "table_mask": table_mask_path.name,
        "item_masks": masks_path.name,
        "items": items,
    }
    artifact_path = folder / f"{prefix}_perception.json"
    artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact


def load_perception_artifact(folder: Path, prefix: str) -> dict[str, Any]:
    path = Path(folder) / f"{prefix}_perception.json"
    return json.loads(path.read_text(encoding="utf-8"))
