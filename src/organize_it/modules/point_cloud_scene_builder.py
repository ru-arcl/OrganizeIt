from typing import Dict, Any, Optional

import numpy as np
import yaml

from .masked_depth_pointcloud import masked_world_points
from .utils import TA_Real_Scene


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid yaml content: {path}")
    return data


def _ensure_depth_m(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Depth must be HxW or HxWx1, got {depth.shape}")
    if depth.max() > 100:
        depth = depth / 1000.0
    return depth.astype(np.float32)


def build_point_cloud_scene(
    scene: TA_Real_Scene,
    intrinsics_path: str,
    extrinsics_path: str,
    save_path: Optional[str] = None,
    declip_depth: bool = True,
) -> Dict[str, Any]:
    if scene.rgb is None or scene.depth is None:
        raise ValueError("TA_Real_Scene 需要包含 rgb 和 depth")

    intr = _load_yaml(intrinsics_path)
    ext = _load_yaml(extrinsics_path)

    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])

    T_world_from_cam = np.asarray(ext["T_world_from_cam"], dtype=np.float32)
    if T_world_from_cam.shape != (4, 4):
        raise ValueError("T_world_from_cam 必须是 4x4 矩阵")

    depth_m = _ensure_depth_m(scene.depth)
    H, W = depth_m.shape

    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    u, v = np.meshgrid(u, v)
    z = depth_m
    valid = np.isfinite(z) & (z > 0)

    # Camera coords: X forward, Y left, Z up (right-handed)
    x = z
    y = -(u - cx) * z / fx
    z = -(v - cy) * z / fy
    points_cam = np.stack([x, y, z], axis=-1)  # HxWx3

    points_flat = points_cam.reshape(-1, 3)
    ones = np.ones((points_flat.shape[0], 1), dtype=np.float32)
    points_h = np.concatenate([points_flat, ones], axis=1)
    points_world = (T_world_from_cam @ points_h.T).T[:, :3]
    points_world = points_world.reshape(H, W, 3)

    items_out: Dict[str, Any] = {}
    for obj_id, obj in scene.objects.items():
        if obj.mask is None:
            continue
        mask = np.asarray(obj.mask).astype(bool)
        if mask.shape != (H, W):
            raise ValueError(f"Mask shape mismatch for {obj_id}: {mask.shape} vs {(H, W)}")
        res = masked_world_points(points_world, valid, depth_m, mask, declip=declip_depth)
        if res is None:
            raise RuntimeError(f"{obj_id}: too few valid depth points")
        pts, valid_depth_pixels, kept_depth_pixels = res
        obj.real_voxels = pts.astype(np.float32)
        items_out[obj_id] = {
            "point_cloud": obj.real_voxels,
            "depth_cliff_declip": bool(declip_depth),
            "valid_depth_pixels": valid_depth_pixels,
            "kept_depth_pixels": kept_depth_pixels,
        }

    output = {
        "items": items_out,
        "camera": {
            "intrinsics": intr,
            "extrinsics": ext,
        },
        "rgb_shape": list(scene.rgb.shape),
        "depth_shape": list(depth_m.shape),
    }

    scene.camera_info["intrinsics"] = intr
    scene.camera_info["extrinsics"] = ext
    scene.set_handling_flag("point_cloud_scene_builder", True)

    return output
