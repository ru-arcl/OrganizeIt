from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import open3d as o3d
import trimesh
from recgen_inference import build_recgen, generate

from organize_it import progress


DEFAULT_CHECKPOINT = "recgen_base.multiview_stereo"
DEFAULT_SURFACE_SAMPLE_POINTS = 20000
DEFAULT_MESH_MAX_FACES = 12000
DEFAULT_MESH_KEEP_RATIO = 0.05
_MIN_VALID_MESH_FACES = 4


def _intrinsics_matrix(camera_info: Dict[str, Any]) -> np.ndarray:
    intr = camera_info.get("intrinsics")
    if not isinstance(intr, dict):
        raise ValueError("scene.camera_info.intrinsics is required")
    return np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _opencv_to_world_pose(pose_opencv_from_obj: np.ndarray, camera_info: Dict[str, Any]) -> np.ndarray:
    ext = camera_info.get("extrinsics", {})
    T_world_from_our = np.asarray(ext["T_world_from_cam"], dtype=np.float64).reshape(4, 4)
    T_our_from_opencv = np.eye(4, dtype=np.float64)
    T_our_from_opencv[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    return T_world_from_our @ T_our_from_opencv @ pose_opencv_from_obj


def _final_opencv_transform(result: Any) -> np.ndarray:
    cam2ncam_inv_translate = np.eye(4, dtype=np.float64)
    cam2ncam_inv_translate[:3, 3] = -np.asarray(result.cam2ncam, dtype=np.float64)[:3, 3]
    cam2ncam_inv_scale = np.eye(4, dtype=np.float64)
    cam2ncam_inv_scale[:3, :3] *= 1.0 / float(result.cam2ncam[0, 0])
    return cam2ncam_inv_scale @ cam2ncam_inv_translate @ np.asarray(result.pose_matrix, dtype=np.float64)


def _split_scaled_mesh_and_rigid_pose(result: Any) -> Tuple[trimesh.Trimesh, np.ndarray, float]:
    T_cv = _final_opencv_transform(result)
    RS = T_cv[:3, :3]
    sx, sy, sz = [float(np.linalg.norm(RS[:, i])) for i in range(3)]
    scale = float((sx + sy + sz) / 3.0)
    if not np.isfinite(scale) or scale <= 1e-8:
        raise RuntimeError(f"Invalid RecGen pose scale: {scale}")

    R = RS / scale
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt

    mesh = result.raw_mesh.copy()
    mesh.apply_scale(scale)

    T_rigid = np.eye(4, dtype=np.float64)
    T_rigid[:3, :3] = R
    T_rigid[:3, 3] = T_cv[:3, 3]
    return mesh, T_rigid, scale


def _recenter_mesh_vertices_and_pose(
    mesh_local: trimesh.Trimesh, pose: np.ndarray
) -> Tuple[trimesh.Trimesh, np.ndarray, Dict[str, Any]]:
    vertices = np.asarray(mesh_local.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
        raise ValueError(f"Invalid mesh vertices shape: {vertices.shape}")
    center = vertices.mean(axis=0)

    mesh_new = mesh_local.copy()
    mesh_new.vertices = vertices - center.reshape(1, 3)

    T_shift = np.eye(4, dtype=np.float64)
    T_shift[:3, 3] = center
    pose_new = np.asarray(pose, dtype=np.float64).reshape(4, 4) @ T_shift
    return (
        mesh_new,
        pose_new,
        {
            "method": "vertex_mean",
            "local_centroid_shift_xyz": center.astype(np.float32).tolist(),
        },
    )


def _sample_world_points(mesh_world: trimesh.Trimesh, target_points: int) -> np.ndarray:
    if target_points <= 0:
        raise ValueError(f"target_points must be positive, got {target_points}")
    if mesh_world.is_empty:
        raise ValueError("mesh_world is empty")
    try:
        pts, _ = trimesh.sample.sample_surface(mesh_world, int(target_points))
        pts = np.asarray(pts, dtype=np.float32)
        if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] > 0:
            return pts
    except Exception:
        pass

    vertices = np.asarray(mesh_world.vertices, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
        raise RuntimeError("Invalid mesh_world vertices")
    replace = vertices.shape[0] < int(target_points)
    idx = np.random.choice(vertices.shape[0], size=int(target_points), replace=replace)
    return vertices[idx].astype(np.float32)


def _trimesh_to_light_dict(mesh: trimesh.Trimesh) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {
        "vertices": np.asarray(mesh.vertices, dtype=np.float32),
        "faces": np.asarray(mesh.faces, dtype=np.int32),
    }
    vertex_colors = getattr(mesh.visual, "vertex_colors", None)
    if vertex_colors is not None:
        vc = np.asarray(vertex_colors)
        if vc.ndim == 2 and vc.shape[0] == out["vertices"].shape[0]:
            out["vertex_colors"] = vc.astype(np.uint8)
    return out


def _simplify_mesh_light_dict(
    mesh: Dict[str, np.ndarray],
    *,
    max_faces: int,
    keep_ratio: float,
    obj_id: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Quadric-decimate a mesh dict; transfer vertex colors by nearest neighbour."""
    vertices = np.asarray(mesh["vertices"], dtype=np.float32)
    faces = np.asarray(mesh["faces"], dtype=np.int32)
    colors = mesh.get("vertex_colors")

    n_faces = int(faces.shape[0])
    stats = {
        "max_faces": int(max_faces),
        "keep_ratio": float(keep_ratio),
        "faces_before": n_faces,
        "faces_after": n_faces,
        "target_faces": n_faces,
        "ratio_faces": n_faces,
    }
    if int(max_faces) <= 0 or float(keep_ratio) <= 0.0 or n_faces <= _MIN_VALID_MESH_FACES:
        return mesh, stats

    ratio_faces = int(n_faces * float(keep_ratio))
    target_faces = min(int(max_faces), ratio_faces)
    target_faces = max(_MIN_VALID_MESH_FACES, min(target_faces, n_faces - 1))
    stats["ratio_faces"] = int(ratio_faces)
    stats["target_faces"] = int(target_faces)
    if target_faces <= 0 or vertices.shape[0] < 4 or faces.shape[0] < 4:
        return mesh, stats

    print(
        "[RecGen] simplifying mesh "
        f"{obj_id}: faces_before={n_faces}, target_faces={target_faces} "
        f"(min(max_faces={int(max_faces)}, ratio_faces={ratio_faces}, keep_ratio={float(keep_ratio):.3f}))",
        flush=True,
    )

    o3m = o3d.geometry.TriangleMesh()
    o3m.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    o3m.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    o3m.remove_degenerate_triangles()
    o3m.remove_duplicated_triangles()
    o3m.remove_unreferenced_vertices()
    o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    o3m.remove_degenerate_triangles()
    o3m.remove_duplicated_triangles()
    o3m.remove_unreferenced_vertices()

    simp_v = np.asarray(o3m.vertices, dtype=np.float32)
    simp_f = np.asarray(o3m.triangles, dtype=np.int32)
    if simp_v.shape[0] < 4 or simp_f.shape[0] < 4:
        return mesh, stats

    out: Dict[str, np.ndarray] = {"vertices": simp_v, "faces": simp_f}
    if colors is not None:
        colors_np = np.asarray(colors, dtype=np.uint8)
        if colors_np.ndim == 2 and colors_np.shape[0] == vertices.shape[0]:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(vertices.astype(np.float64))
            kdt = o3d.geometry.KDTreeFlann(pcd)
            out_cols = np.zeros((simp_v.shape[0], colors_np.shape[1]), dtype=np.uint8)
            for i, v in enumerate(simp_v):
                _, idx, _ = kdt.search_knn_vector_3d(v.astype(np.float64), 1)
                out_cols[i] = colors_np[int(idx[0])]
            out["vertex_colors"] = out_cols
    stats["faces_after"] = int(simp_f.shape[0])
    return out, stats


# --------------------------------------------------------------------------
# RecGen pipeline
# --------------------------------------------------------------------------
def reconstruct(scene) -> None:
    """Attach reconstructed meshes and poses directly to the scene."""
    if not scene.objects:
        raise ValueError("No GT objects to reconstruct")
    pipeline = build_recgen.build(DEFAULT_CHECKPOINT)
    for obj_id in progress.objects("recgen", sorted(scene.objects)):
        _reconstruct_object(pipeline, scene, obj_id)
    scene.set_handling_flag("voxel_completion", True)


def _reconstruct_object(pipeline, scene, obj_id: str) -> None:
    rgb = np.asarray(getattr(scene, "rgb", None))
    depth = np.asarray(getattr(scene, "depth", None))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"scene.rgb must be HxWx3, got {rgb.shape}")
    if depth.ndim != 2:
        raise ValueError(f"scene.depth must be HxW, got {depth.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    camera_info = getattr(scene, "camera_info", {}) or {}
    K = _intrinsics_matrix(camera_info)

    obj = scene.objects[obj_id]
    mask = np.asarray(getattr(obj, "mask"), dtype=bool)
    if mask.shape != depth.shape:
        raise ValueError(f"{obj_id} mask shape {mask.shape} != depth shape {depth.shape}")
    if not mask.any():
        raise ValueError(f"{obj_id} mask is empty")

    print(f"[RecGen] running {obj_id}: mask_pixels={int(mask.sum())}", flush=True)

    result = generate(
        pipeline,
        image=rgb,
        depth=depth,
        mask=mask.astype(np.uint8) * 255,
        intrinsics=K,
        seed=42,
        mask_erosion_enabled=True,
    )
    mesh_local, T_cv_rigid, _ = _split_scaled_mesh_and_rigid_pose(result)
    mesh_local, T_cv_rigid, _ = _recenter_mesh_vertices_and_pose(mesh_local, T_cv_rigid)
    T_world = _opencv_to_world_pose(T_cv_rigid, camera_info)

    # Sample world-space surface voxels from the full-resolution mesh BEFORE
    # simplification so the point cloud stays dense.
    mesh_world = mesh_local.copy()
    mesh_world.apply_transform(T_world)
    points_world = _sample_world_points(mesh_world, DEFAULT_SURFACE_SAMPLE_POINTS)

    # Simplify the stored mesh to the requested face budget.
    light = _trimesh_to_light_dict(mesh_local)
    light_simplified, mesh_simplification = _simplify_mesh_light_dict(
        light,
        max_faces=DEFAULT_MESH_MAX_FACES,
        keep_ratio=DEFAULT_MESH_KEEP_RATIO,
        obj_id=obj_id,
    )
    if mesh_simplification["faces_after"] != mesh_simplification["faces_before"]:
        print(
            "[RecGen] mesh simplified "
            f"{obj_id}: {mesh_simplification['faces_before']} -> "
            f"{mesh_simplification['faces_after']} faces "
            f"(target={mesh_simplification['target_faces']})",
            flush=True,
        )

    obj.any6d_scaled_mesh = light_simplified
    obj.any6d_original_pose = T_world.astype(np.float32)
    obj.complete_voxels = points_world.astype(np.float32)
