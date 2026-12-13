"""
Goal depth matching module (new strategy).

- Input: goal RGB (already resized to current resolution in scene.goal_image)
- Predict goal depth
- Segment table on current and goal images with SAM3
- Use current/goal table-mask intersection for alignment
- Solve global affine depth correction d_aligned = a * d_pred + b
  using table prior z_world = 0
- Store aligned depth in scene.goal_estimate_depth (unit: mm)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _build_K_from_camera_info(camera_info: dict) -> np.ndarray:
    intr = camera_info["intrinsics"]
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _scale_intrinsics(K: np.ndarray, src_hw: Tuple[int, int], dst_hw: Tuple[int, int]) -> np.ndarray:
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if (src_h, src_w) == (dst_h, dst_w):
        return K.copy()
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    K2 = K.copy().astype(np.float32)
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def _solve_depth_affine_by_table_z0(
    depth_pred_m: np.ndarray,
    table_mask: np.ndarray,
    K: np.ndarray,
    T_world_from_cam: np.ndarray,
) -> Tuple[float, float, Dict[str, float]]:
    H, W = depth_pred_m.shape

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    uk = (uu - cx) / fx
    vk = (vv - cy) / fy

    r31 = float(T_world_from_cam[2, 0])
    r32 = float(T_world_from_cam[2, 1])
    r33 = float(T_world_from_cam[2, 2])
    tz = float(T_world_from_cam[2, 3])

    # z_world = d * k + tz for our camera convention
    k = r31 - r32 * uk - r33 * vk

    valid = table_mask.astype(bool) & np.isfinite(depth_pred_m) & (depth_pred_m > 0) & np.isfinite(k)
    valid &= np.abs(k) > 1e-8
    if int(valid.sum()) < 200:
        raise RuntimeError(f"Too few table pixels for alignment: {int(valid.sum())}")

    d = depth_pred_m[valid].astype(np.float64)
    kv = k[valid].astype(np.float64)

    # a*(d*k) + b*k = -tz
    A = np.stack([d * kv, kv], axis=1)
    y = np.full((A.shape[0],), -tz, dtype=np.float64)

    x1, *_ = np.linalg.lstsq(A, y, rcond=None)
    res1 = A @ x1 - y
    mad = float(np.median(np.abs(res1 - np.median(res1))) + 1e-9)
    keep = np.abs(res1) < 3.5 * mad
    if int(keep.sum()) >= 200:
        x2, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    else:
        x2 = x1

    a = float(x2[0])
    b = float(x2[1])

    z_before = d * kv + tz
    z_after = (a * d + b) * kv + tz
    report = {
        "table_pixels_used": float(d.size),
        "z_before_mean": float(np.mean(z_before)),
        "z_before_mae": float(np.mean(np.abs(z_before))),
        "z_before_rmse": float(np.sqrt(np.mean(z_before**2))),
        "z_after_mean": float(np.mean(z_after)),
        "z_after_mae": float(np.mean(np.abs(z_after))),
        "z_after_rmse": float(np.sqrt(np.mean(z_after**2))),
    }
    return a, b, report
