"""Masked RGBD point-cloud helpers with depth-cliff de-clip."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


DEFAULT_DECLIP_BIN_M = 0.01
DEFAULT_DECLIP_FRAC = 0.1
DEFAULT_DECLIP_GAP_BINS = 2
DEFAULT_ROBUST_Q_LOW = 0.01
DEFAULT_ROBUST_Q_HIGH = 0.99


def ensure_depth_m(depth: np.ndarray) -> np.ndarray:
    """Squeeze to HxW and convert mm->m when needed."""
    depth = np.asarray(depth, dtype=np.float32)
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Depth must be HxW, got {depth.shape}")
    if depth.max() > 100:
        depth = depth / 1000.0
    return depth.astype(np.float32)


def backproject_world(
    depth: np.ndarray,
    intrinsics: dict | np.ndarray,
    T_world_from_cam: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project a depth map to world/table frame.

    Returns ``(points_world HxWx3, valid HxW bool, depth_m HxW)``. Camera
    convention matches ``point_cloud_scene_builder``.
    """
    if isinstance(intrinsics, np.ndarray):
        K = np.asarray(intrinsics, dtype=np.float32)
        if K.shape != (3, 3):
            raise ValueError(f"intrinsics matrix must be 3x3, got {K.shape}")
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
    else:
        fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
        cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    T = np.asarray(T_world_from_cam, dtype=np.float32)
    if T.shape != (4, 4):
        raise ValueError(f"T_world_from_cam must be 4x4, got {T.shape}")

    depth_m = ensure_depth_m(depth)
    height, width = depth_m.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    z = depth_m
    valid = np.isfinite(z) & (z > 0)

    x = z
    y = -(u - cx) * z / fx
    zz = -(v - cy) * z / fy
    pts_cam = np.stack([x, y, zz], axis=-1).reshape(-1, 3)
    pts_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1), dtype=np.float32)], axis=1)
    pts_world = (T @ pts_h.T).T[:, :3]
    return pts_world.reshape(height, width, 3), valid, depth_m


def foreground_depth_cut(
    depths: np.ndarray,
    bin_m: float = DEFAULT_DECLIP_BIN_M,
    frac: float = DEFAULT_DECLIP_FRAC,
    min_gap_bins: int = DEFAULT_DECLIP_GAP_BINS,
) -> float:
    """Far-side depth cutoff in metres for one object's masked camera depths."""
    d = np.asarray(depths, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size < 16:
        return np.inf
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < bin_m:
        return np.inf
    n_bins = max(2, int(np.ceil((d_max - d_min) / bin_m)))
    hist, edges = np.histogram(d, bins=n_bins, range=(d_min, d_max))
    thresh = max(1.0, frac * float(hist.max()))
    occupied = hist >= thresh

    peak = int(np.argmax(hist))
    k = peak
    while k + 1 < len(hist) and occupied[k + 1]:
        k += 1
    if (len(hist) - 1 - k) < min_gap_bins:
        return np.inf
    return float(edges[k + 1])


def masked_world_points(
    pts_world: np.ndarray,
    valid: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    *,
    declip: bool = True,
    bin_m: float = DEFAULT_DECLIP_BIN_M,
    frac: float = DEFAULT_DECLIP_FRAC,
    gap_bins: int = DEFAULT_DECLIP_GAP_BINS,
) -> Optional[Tuple[np.ndarray, int, int]]:
    """World-frame points for ``mask & valid``, optionally dropping far depth cliffs.

    Returns ``(points, valid_depth_pixels, kept_depth_pixels)`` or ``None`` when
    fewer than 8 usable points remain.
    """
    mask = np.asarray(mask).astype(bool)
    if mask.shape != valid.shape or mask.shape != depth_m.shape:
        raise ValueError(f"mask/depth shape mismatch: mask={mask.shape}, depth={depth_m.shape}")
    use = mask & valid
    n_in = int(use.sum())
    if n_in < 8:
        return None
    if declip:
        cut = foreground_depth_cut(depth_m[use], bin_m, frac, gap_bins)
        if np.isfinite(cut):
            use = use & (depth_m <= cut)
    n_kept = int(use.sum())
    pts = pts_world[use]
    if pts.shape[0] < 8:
        return None
    return pts, n_in, n_kept


def robust_inlier_points(
    points: np.ndarray,
    q_low: float = DEFAULT_ROBUST_Q_LOW,
    q_high: float = DEFAULT_ROBUST_Q_HIGH,
) -> np.ndarray:
    """Keep points inside the per-axis quantile box."""
    pts = _valid_points(points)
    lo = np.quantile(pts, float(q_low), axis=0)
    hi = np.quantile(pts, float(q_high), axis=0)
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    inliers = pts[keep]
    return inliers if len(inliers) >= 3 else pts


def robust_points_bbox(
    points: np.ndarray,
    q_low: float = DEFAULT_ROBUST_Q_LOW,
    q_high: float = DEFAULT_ROBUST_Q_HIGH,
) -> dict[str, np.ndarray]:
    pts = _valid_points(points)
    mn = np.quantile(pts, float(q_low), axis=0).astype(np.float32)
    mx = np.quantile(pts, float(q_high), axis=0).astype(np.float32)
    return {"min": mn, "max": mx, "center": ((mn + mx) * 0.5).astype(np.float32)}


def _valid_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"points must be non-empty Nx3, got {pts.shape}")
    return pts
