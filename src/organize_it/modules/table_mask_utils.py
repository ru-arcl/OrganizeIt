from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .sam3 import Sam3Segmenter


def _make_segmenter(confidence_threshold: float):
    return Sam3Segmenter(confidence_threshold=confidence_threshold, keep_model_loaded=True)


# "table surface", not "tabletop": on the 0714 real captures (a cloth-covered
# table with no visible edge or legs) SAM3 returns NOTHING for "tabletop" on
# some frames -- scene 017 yields zero masks even at confidence 0.05, so it is
# the word itself, not the threshold. Measured over 10 of those scenes,
# "table surface" segments the same region (the three candidate words agree to
# within 0.2% of the pixels) but with a far healthier score: 0.73-0.98 (median
# 0.96) versus "tabletop"'s 0.49-0.77 with one outright failure.
TABLE_MASK_PROMPTS = ["table surface"]
TABLE_RECOGNITION_USE_DEPTH_INFERNO_BLEND = True
TABLE_RECOGNITION_DEPTH_BLEND_ALPHA = 0.35
TABLE_RECOGNITION_DEPTH_PERCENTILES = (2.0, 98.0)


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    m = np.asarray(mask).astype(bool)
    if m.shape != (height, width):
        m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return m


def _save_binary_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.asarray(mask).astype(np.uint8) * 255)


def _save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image_rgb), cv2.COLOR_RGB2BGR))


def _normalize_depth_u8(depth: np.ndarray) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 1:
        d = d[0]
    if d.ndim != 2:
        raise ValueError(f"Depth must be HxW, got {d.shape}")
    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        raise ValueError("Depth has no valid positive pixels for table recognition.")
    lo_pct, hi_pct = TABLE_RECOGNITION_DEPTH_PERCENTILES
    lo, hi = np.percentile(d[valid], [float(lo_pct), float(hi_pct)])
    if not np.isfinite(lo) or not np.isfinite(hi) or float(hi) <= float(lo):
        raise ValueError(f"Bad depth percentile range for table recognition: lo={lo}, hi={hi}")
    norm = (d - float(lo)) / (float(hi) - float(lo))
    return (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)


def _depth_inferno_rgb(depth: np.ndarray, height: int, width: int) -> np.ndarray:
    depth_u8 = _normalize_depth_u8(depth)
    if depth_u8.shape != (height, width):
        depth_u8 = cv2.resize(depth_u8, (width, height), interpolation=cv2.INTER_LINEAR)
    vis_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def _table_recognition_image(image_rgb: np.ndarray, depth: Optional[np.ndarray]) -> np.ndarray:
    image_rgb = np.asarray(image_rgb, dtype=np.uint8)
    if not TABLE_RECOGNITION_USE_DEPTH_INFERNO_BLEND or depth is None:
        return image_rgb
    height, width = image_rgb.shape[:2]
    depth_rgb = _depth_inferno_rgb(depth, height, width)
    alpha = float(TABLE_RECOGNITION_DEPTH_BLEND_ALPHA)
    out = image_rgb.astype(np.float32) * (1.0 - alpha) + depth_rgb.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def clean_largest_table_mask(mask: np.ndarray, min_area: int = 2000) -> np.ndarray:
    m = np.asarray(mask).astype(bool).astype(np.uint8) * 255
    k = np.ones((5, 5), dtype=np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    num, labels, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
    if num <= 1:
        return m > 0

    areas = stats[:, cv2.CC_STAT_AREA]
    best_idx = 0
    best_area = 0
    for i in range(1, num):
        area = int(areas[i])
        if area > best_area:
            best_area = area
            best_idx = i

    if best_area < int(min_area):
        return m > 0
    return labels == best_idx


def _segment_table_once(
    segmenter,
    seg_input: np.ndarray,
    height: int,
    width: int,
    *,
    save_path: Optional[str],
    table_save_name: str,
) -> np.ndarray:
    """Run one SAM3 ``tabletop`` pass and return the cleaned largest mask."""
    table_scene = segmenter(
        image_rgb=seg_input,
        prompts=TABLE_MASK_PROMPTS,
        depth=None,
        scene=None,
        save_path=save_path,
        save_name=table_save_name,
    )
    raw_table_mask = np.zeros((height, width), dtype=bool)
    for obj in table_scene.objects.values():
        if obj.mask is None:
            continue
        raw_table_mask |= _resize_mask(obj.mask, height, width)
    return clean_largest_table_mask(raw_table_mask)


def build_table_mask(
    image_rgb: np.ndarray,
    save_path: Optional[str],
    *,
    depth: Optional[np.ndarray] = None,
    table_save_name: str = "goal_table",
    clean_save_name: str = "goal_table_mask_clean.png",
    confidence_threshold: float = 0.2,
    fallback_min_pixels: int = 200,
) -> np.ndarray:
    """Segment table/tabletop and clean the largest connected table mask.

    The depth-inferno blend is the PRIMARY recognition input -- blending depth
    in helps SAM3 keep the table apart from the (similarly colored) floor.
    But the blend uses whatever depth is handed in: real sensor depth for the
    current view, a DepthAnything *prediction* for the goal view. A poor goal
    depth prediction can tint the image enough that SAM3 returns ZERO
    ``tabletop`` pixels. So when the blended pass yields fewer than
    ``fallback_min_pixels`` table pixels we retry once on the clean RGB, which
    still segments fine when the blend was the only thing confusing SAM3.
    """
    image_rgb = np.asarray(image_rgb)
    height, width = image_rgb.shape[:2]
    segment_rgb = _table_recognition_image(image_rgb, depth)
    blend_applied = not np.array_equal(segment_rgb, image_rgb)

    segmenter = _make_segmenter(confidence_threshold)
    try:
        cleaned = _segment_table_once(
            segmenter,
            segment_rgb,
            height,
            width,
            save_path=save_path,
            table_save_name=table_save_name,
        )
        if blend_applied and int(cleaned.sum()) < int(fallback_min_pixels):
            print(
                f"[table_mask] depth-blended input gave {int(cleaned.sum())} "
                f"table px (< {int(fallback_min_pixels)}); retrying on clean RGB."
            )
            cleaned = _segment_table_once(
                segmenter,
                np.asarray(image_rgb, dtype=np.uint8),
                height,
                width,
                save_path=save_path,
                table_save_name=table_save_name,
            )
    finally:
        segmenter.close()

    if save_path is not None:
        out_dir = Path(save_path)
        if blend_applied:
            _save_rgb(out_dir / f"{table_save_name}_recognition_input.png", segment_rgb)
        _save_binary_mask(out_dir / clean_save_name, cleaned)

    return cleaned
