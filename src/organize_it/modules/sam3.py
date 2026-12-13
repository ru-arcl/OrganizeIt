import gc
import os
import re
import warnings
from typing import Dict, List, Any, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from . import prompts as prompt_module
from .utils import TA_Real_Object, TA_Real_Scene
from .vlm import codex


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    m1 = m1 > 0.5
    m2 = m2 > 0.5
    inter = np.logical_and(m1, m2).sum()
    area1 = m1.sum()
    area2 = m2.sum()
    denom = min(area1, area2)
    return 0.0 if denom == 0 else inter / denom


def _ensure_hw_mask(mask: np.ndarray, H: int, W: int) -> np.ndarray:
    m = mask
    if m.ndim == 3:
        m = m[0]
    m = m.astype(np.uint8)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(bool)


def _add_detection_with_dedup(
    dets: List[Dict[str, Any]],
    new_det: Dict[str, Any],
    iou_thr: float = 0.7,
    prefer_higher_score: bool = True,
):
    mask_new = new_det["mask"]
    if mask_new.ndim == 3:
        mask_new = mask_new[0]
    mask_new = mask_new > 0.5

    best_iou, best_idx = 0.0, -1
    for i, d in enumerate(dets):
        m = d["mask"]
        if m.ndim == 3:
            m = m[0]
        iou = _mask_iou(mask_new, m)
        if iou > best_iou:
            best_iou, best_idx = iou, i

    if best_iou < iou_thr:
        dets.append(new_det)
    elif prefer_higher_score and new_det["score"] > dets[best_idx]["score"]:
        dets[best_idx] = new_det


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        if image.dtype in (np.float16, np.float32, np.float64) and image.max() <= 1.0 + 1e-6:
            image = (image * 255.0).clip(0, 255).astype(np.uint8)
        else:
            image = image.clip(0, 255).astype(np.uint8)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"RGB must be (H,W,3[+]), got {image.shape}")
    if image.shape[2] > 3:
        image = image[..., :3]
    return image


def _color_map(n: int) -> List[np.ndarray]:
    if n <= 0:
        return []
    colors = []
    for i in range(n):
        hue = int(180 * (i / max(n, 1)))
        color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
        colors.append(color.astype(np.float32))
    return colors


def _normalize_object_id(label: str) -> str:
    obj_id = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower())
    obj_id = re.sub(r"_+", "_", obj_id).strip("_")
    if not obj_id:
        raise ValueError(f"Cannot build object id from label: {label!r}")
    return obj_id


def _label_candidates(mask: np.ndarray, max_candidates: int = 80) -> List[Tuple[int, int, float]]:
    m = np.asarray(mask).astype(bool)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if num <= 1:
        return []

    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = labels == best
    ys, xs = np.where(comp)
    if len(xs) == 0:
        return []

    dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
    pos = dist > 0
    scores = dist[pos]
    py, px = np.where(pos)
    if scores.size == 0:
        return []

    keep = min(int(max_candidates) * 12, int(scores.size))
    if keep < scores.size:
        idx = np.argpartition(scores, -keep)[-keep:]
    else:
        idx = np.arange(scores.size)
    idx = idx[np.argsort(scores[idx])[::-1]]

    min_sep = max(6.0, float(min(comp.shape)) / 80.0)
    candidates: List[Tuple[int, int, float]] = []
    for i in idx:
        x, y, score = int(px[i]), int(py[i]), float(scores[i])
        if any((x - cx) ** 2 + (y - cy) ** 2 < min_sep**2 for cx, cy, _ in candidates):
            continue
        candidates.append((x, y, score))
        if len(candidates) >= int(max_candidates):
            break
    return candidates


def _label_rect(
    center_x: int,
    center_y: int,
    text_w: int,
    text_h: int,
    baseline: int,
    image_w: int,
    image_h: int,
    pad: int,
) -> Tuple[int, int, int, int]:
    box_w = text_w + pad * 2
    box_h = text_h + baseline + pad * 2
    x0 = int(center_x - box_w / 2)
    y0 = int(center_y - box_h / 2)
    x0 = max(0, min(image_w - box_w, x0))
    y0 = max(0, min(image_h - box_h, y0))
    return x0, y0, x0 + box_w, y0 + box_h


def _auto_text_color(image_rgb: np.ndarray, rect: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
    x0, y0, x1, y1 = rect
    patch = image_rgb[y0:y1, x0:x1, :3]
    if patch.size == 0:
        return (255, 255, 255)
    rgb = patch.astype(np.float32)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return (0, 0, 0) if float(np.mean(luminance)) > 150.0 else (255, 255, 255)


def _text_pixel_mask(
    image_shape: Tuple[int, int],
    text: str,
    origin: Tuple[int, int],
    font: int,
    scale: float,
    thickness: int,
) -> np.ndarray:
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.putText(mask, text, origin, font, scale, 255, thickness, cv2.LINE_AA)
    return mask > 0


def draw_segmentation_labels(
    image_rgb: np.ndarray,
    labels: List[Tuple[str, np.ndarray, np.ndarray]],
) -> np.ndarray:
    H, W = image_rgb.shape[:2]
    item_masks = [_ensure_hw_mask(mask, H, W) for _, mask, _ in labels]
    occupied_text = np.zeros((H, W), dtype=bool)
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = 4

    for label_idx, (text, _, color) in enumerate(labels):
        text = str(text)
        m = item_masks[label_idx]
        other_objects = np.zeros((H, W), dtype=bool)
        for other_idx, other_mask in enumerate(item_masks):
            if other_idx != label_idx:
                other_objects |= other_mask

        candidates = _label_candidates(m)
        if not candidates:
            continue

        scale = 0.6
        (text_w, text_h), baseline = cv2.getTextSize(str(text), font, scale, 2)
        if text_w > W - pad * 4:
            scale = max(0.35, scale * (W - pad * 4) / max(1, text_w))
            (text_w, text_h), baseline = cv2.getTextSize(str(text), font, scale, 2)

        best_rect = None
        best_text_mask = None
        best_score = None
        for cx, cy, dist_score in candidates:
            rect = _label_rect(cx, cy, text_w, text_h, baseline, W, H, pad)
            x0, y0, _, _ = rect
            origin = (x0 + pad, y0 + pad + text_h)
            text_mask = _text_pixel_mask((H, W), text, origin, font, scale, 2)
            text_pixels = max(1, int(text_mask.sum()))
            self_overlap = int(np.logical_and(text_mask, m).sum())
            if self_overlap == 0:
                continue
            other_overlap = int(np.logical_and(text_mask, other_objects).sum())
            label_overlap = int(np.logical_and(text_mask, occupied_text).sum())
            outside_self = text_pixels - self_overlap
            score = (
                label_overlap / text_pixels,
                other_overlap / text_pixels,
                outside_self / text_pixels,
                -dist_score,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_rect = rect
                best_text_mask = text_mask
                if label_overlap == 0 and other_overlap == 0:
                    break
        if best_rect is None or best_text_mask is None:
            continue

        x0, y0, x1, y1 = best_rect
        text_color = _auto_text_color(image_rgb, best_rect)
        cv2.putText(
            image_rgb,
            str(text),
            (x0 + pad, y0 + pad + text_h),
            font,
            scale,
            text_color,
            2,
            cv2.LINE_AA,
        )
        occupied_text |= best_text_mask
    return image_rgb


HIGHLIGHT_OUTLINE_RGB = (255, 199, 44)  # gold
HIGHLIGHT_OUTLINE_PX = 3


def _draw_mask_outline(
    canvas: np.ndarray,
    mask: np.ndarray,
    color_rgb: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Stroke a mask's outer boundary onto ``canvas`` (modified in place)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    cv2.drawContours(canvas, contours, -1, tuple(float(c) for c in color_rgb), thickness, cv2.LINE_AA)


def _save_segmentation_visualization(
    image_rgb: np.ndarray,
    items: Dict[str, Dict[str, Any]],
    save_path: str,
    highlight_keys: Optional[List[str]] = None,
    highlight_color: Tuple[int, int, int] = HIGHLIGHT_OUTLINE_RGB,
    highlight_thickness: int = HIGHLIGHT_OUTLINE_PX,
):
    """Colour-fill every mask; optionally gold-outline the ``highlight_keys`` ones.

    The fill colour of a mask only encodes its index in ``items``, so it cannot
    say "this is the one that matters". ``highlight_keys`` strokes those masks'
    boundaries in ``highlight_color`` on top of the fills -- e.g. the executor
    marking the mask it picked as the grasp target out of everything SAM3 saw.
    """
    if not items:
        cv2.imwrite(save_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        return

    overlay = image_rgb.copy().astype(np.float32)
    colors = _color_map(len(items))
    labels = []

    for idx, (key, item) in enumerate(items.items()):
        mask = _ensure_hw_mask(item["mask"], *image_rgb.shape[:2])
        color = colors[idx]
        overlay[mask] = overlay[mask] * 0.5 + color * 0.5
        labels.append((key, mask, color))

    # Outline after every fill (so a later mask cannot paint over it) but before
    # the labels (so the text stays on top and readable).
    highlight = {str(k) for k in (highlight_keys or ())}
    if highlight:
        for key, mask, _ in labels:
            if str(key) in highlight:
                _draw_mask_outline(overlay, mask, highlight_color, highlight_thickness)

    draw_segmentation_labels(overlay, labels)
    overlay_uint8 = overlay.clip(0, 255).astype(np.uint8)
    cv2.imwrite(save_path, cv2.cvtColor(overlay_uint8, cv2.COLOR_RGB2BGR))


def _crop_by_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    pad_ratio: float = 0.08,
) -> Optional[Image.Image]:
    m = np.asarray(mask).astype(bool)
    ys, xs = np.where(m)
    if len(xs) == 0 or len(ys) == 0:
        return None
    h, w = image_rgb.shape[:2]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x = max(2, int((x2 - x1 + 1) * pad_ratio))
    pad_y = max(2, int((y2 - y1 + 1) * pad_ratio))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)
    crop = image_rgb[y1 : y2 + 1, x1 : x2 + 1]
    if crop.size == 0:
        return None
    return Image.fromarray(crop)


def _candidate_labels(prompts: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for p in prompts:
        label = p.strip()
        if not label or label == "object":
            continue
        if label not in seen:
            out.append(label)
            seen.add(label)
    return out


def _relabel_object_detections_with_vlm(
    detections: List[Dict[str, Any]],
    image_rgb: np.ndarray,
    prompts: List[str],
) -> List[Dict[str, str]]:
    candidates = _candidate_labels(prompts)
    relabel_events: List[Dict[str, str]] = []
    if not candidates:
        return relabel_events

    identify_prompt = prompt_module.Unrecognized_Items_Identification_PROMPT.format(
        candidate_list=", ".join(candidates)
    )
    candidate_set = set(candidates)

    for det in detections:
        if det.get("label") != "object":
            continue

        crop = _crop_by_mask(image_rgb, det["mask"])
        if crop is None:
            warnings.warn("SAM3 object crop 为空，保持 label='object'")
            continue

        try:
            pred = codex(identify_prompt, crop)
        except Exception as e:
            warnings.warn(f"VLM 重标注失败，保持 label='object': {e}")
            continue

        pred = pred.strip().splitlines()[0].strip() if pred.strip() else ""
        if not pred:
            warnings.warn("VLM 返回空字符串，保持 label='object'")
            continue
        if pred not in candidate_set:
            warnings.warn(f"VLM 返回值 '{pred}' 不在候选集合中，仍将其替换 object。")
        relabel_events.append({"from": "object", "to": pred})
        det["label"] = pred
    return relabel_events


class Sam3Segmenter:
    """
    SAM3 segmentation module.

    Call with RGB image + prompts, return TA_Real_Scene:
      - scene.objects will be filled with TA_Real_Object (mask set)
      - scene.handling_flags["sam3"] = True
    """

    def __init__(
        self,
        confidence_threshold: float = 0.2,
        keep_model_loaded: bool = False,
        compile_model: bool = False,
        max_prompts: int = 32,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.keep_model_loaded = bool(keep_model_loaded)
        self.compile_model = bool(compile_model)
        # Max unique prompts per text-forward pass. SAM3 reserves roughly
        # linearly more VRAM with the prompt batch (~14 GB reserved at 32 on
        # the 4090 measurements). Larger requests are split into sequential
        # batches sharing the image encoder state, then deduped together --
        # transparent to callers.
        self.max_prompts = max(1, int(max_prompts))
        self._torch = None
        self._sam_model = None
        self._sam_processor = None

    def _build_runtime(self):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        sam_model = build_sam3_image_model(compile=self.compile_model)
        sam_processor = Sam3Processor(
            sam_model,
            confidence_threshold=self.confidence_threshold,
        )
        return torch, sam_model, sam_processor

    def _acquire_runtime(self):
        if self.keep_model_loaded:
            if self._torch is None or self._sam_model is None or self._sam_processor is None:
                self._torch, self._sam_model, self._sam_processor = self._build_runtime()
            return self._torch, self._sam_model, self._sam_processor, False

        torch, sam_model, sam_processor = self._build_runtime()
        return torch, sam_model, sam_processor, True

    def close(self) -> None:
        torch = self._torch
        self._sam_processor = None
        self._sam_model = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __call__(
        self,
        image_rgb: np.ndarray,
        prompts: List[str],
        depth: Optional[np.ndarray] = None,
        scene: Optional[TA_Real_Scene] = None,
        save_path: Optional[str] = None,
        save_name: str = "current",
        debug_info: Optional[Dict[str, Any]] = None,
        relabel: bool = True,
    ) -> TA_Real_Scene:
        """Segment ``image_rgb`` by ``prompts``.

        ``relabel`` controls the VLM pass that renames ``object`` detections
        (the catch-all prompt) into one of the named candidates. It costs one
        VLM round-trip PER such detection -- 6-10s each -- so callers that
        never read the label should pass False. The label determines the
        returned object ids, so the pipeline, whose downstream steps classify
        objects by those ids, needs it on.
        """
        if not prompts:
            raise ValueError("prompts 不能为空")

        raw_prompts = [str(prompt) for prompt in prompts]
        normalized_prompts = [prompt.strip() for prompt in raw_prompts if str(prompt).strip()]
        if not normalized_prompts:
            raise ValueError("prompts 不能为空")
        prompts = list(dict.fromkeys(normalized_prompts))

        image_rgb = _ensure_rgb_uint8(image_rgb)
        H, W = image_rgb.shape[:2]

        torch = None
        sam_model = None
        sam_processor = None
        state = None
        should_cleanup_runtime = False
        image_pil = Image.fromarray(image_rgb)
        detections: List[Dict[str, Any]] = []

        # Chunk text prompts into batches of at most ``self.max_prompts`` so a
        # caller asking for e.g. 80 prompts on a box sized for 32 doesn't OOM
        # the GPU. The image encoder runs once (state is shared); only the
        # text matching head re-runs per batch. _add_detection_with_dedup
        # handles cross-batch IoU dedup naturally because all batches push
        # into the same ``detections`` list.
        chunk_size = int(self.max_prompts)
        prompt_chunks = [prompts[i : i + chunk_size] for i in range(0, len(prompts), chunk_size)]
        text_forward_count = 0

        try:
            torch, sam_model, sam_processor, should_cleanup_runtime = self._acquire_runtime()

            with torch.inference_mode():
                state = sam_processor.set_image(image_pil)
                for chunk in prompt_chunks:
                    output = sam_processor.set_text_prompts(prompts=chunk, state=state)
                    text_forward_count += 1

                    masks = output.get("masks")
                    if masks is None:
                        del output
                        continue
                    boxes = output["boxes"]
                    scores = output["scores"]
                    prompt_indices = output.get("prompt_indices")
                    if prompt_indices is None:
                        prompt_indices = torch.zeros(
                            (masks.shape[0],), device=scores.device, dtype=torch.long
                        )
                    num_masks = masks.shape[0]

                    for i in range(num_masks):
                        prompt_idx = int(prompt_indices[i].item())
                        prompt = chunk[prompt_idx]
                        mask_np = masks[i].detach().cpu().numpy()
                        box_np = boxes[i].detach().cpu().numpy()
                        score = float(scores[i])

                        _add_detection_with_dedup(
                            detections,
                            {
                                "mask": _ensure_hw_mask(mask_np, H, W),
                                "box": box_np,
                                "score": score,
                                "label": prompt,
                            },
                            iou_thr=0.7,
                            prefer_higher_score=(prompt != "object"),
                        )

                    del boxes, scores, prompt_indices, masks, output
                    # Free per-chunk activations before the next text forward
                    # so peak VRAM stays at ``max_prompts`` worth even on a
                    # multi-chunk request.
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        finally:
            if state is not None:
                del state
            if should_cleanup_runtime:
                if sam_processor is not None:
                    del sam_processor
                if sam_model is not None:
                    del sam_model
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()

        before_counts: Dict[str, int] = {}
        for det in detections:
            label = str(det["label"])
            before_counts[label] = before_counts.get(label, 0) + 1

        relabel_events = (
            _relabel_object_detections_with_vlm(
                detections=detections,
                image_rgb=image_rgb,
                prompts=prompts,
            )
            if relabel
            else []
        )

        after_counts: Dict[str, int] = {}
        for det in detections:
            label = str(det["label"])
            after_counts[label] = after_counts.get(label, 0) + 1

        # Build output dict with suffix rules.
        prompt_counts: Dict[str, int] = {}
        for det in detections:
            obj_id = _normalize_object_id(str(det["label"]))
            prompt_counts[obj_id] = prompt_counts.get(obj_id, 0) + 1

        prompt_seen: Dict[str, int] = {}
        items: Dict[str, Dict[str, Any]] = {}
        for det in detections:
            prompt = str(det["label"])
            obj_id = _normalize_object_id(prompt)
            prompt_seen[obj_id] = prompt_seen.get(obj_id, 0) + 1
            if prompt_counts[obj_id] > 1:
                key = f"{obj_id}_{prompt_seen[obj_id]}"
            else:
                key = obj_id

            items[key] = {
                "name": prompt,
                "mask": det["mask"].astype(bool),
                "score": float(det.get("score", 0.0)),
                "box": np.asarray(det.get("box"), dtype=np.float32).tolist()
                if det.get("box") is not None
                else None,
            }

        if debug_info is not None:
            debug_info.clear()
            debug_info.update(
                {
                    "save_name": save_name,
                    "prompts": list(raw_prompts),
                    "unique_prompts": list(prompts),
                    "sam3_image_forward_count": 1,
                    "sam3_text_forward_count": int(text_forward_count),
                    "sam3_prompt_batch_size": int(self.max_prompts),
                    "sam3_max_prompts": int(self.max_prompts),
                    "counts_before_vlm_relabel": before_counts,
                    "counts_after_vlm_relabel": after_counts,
                    "vlm_relabel_events": relabel_events,
                    "final_instance_keys": list(items.keys()),
                }
            )

        if scene is None:
            scene = TA_Real_Scene(rgb=image_rgb, depth=depth)
        else:
            if scene.rgb is None:
                scene.rgb = image_rgb
            if depth is not None and scene.depth is None:
                scene.depth = depth

        for obj_id, item in items.items():
            obj = scene.objects.get(obj_id)
            if obj is None:
                obj = TA_Real_Object(obj_id=obj_id)
            obj.mask = item.get("mask")
            obj.add_meta(
                "sam3",
                {
                    "label": item.get("name"),
                    "score": float(item.get("score", 0.0)),
                    "box": item.get("box"),
                },
            )
            scene.objects[obj_id] = obj

        scene.set_handling_flag("sam3", True)

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            png_path = os.path.join(save_path, f"{save_name}_segmentation.png")
            _save_segmentation_visualization(image_rgb, items, png_path)

        return scene
