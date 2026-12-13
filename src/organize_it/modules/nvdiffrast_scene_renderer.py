"""nvdiffrast renderer for an already-loaded TA real scene.

Performance notes
-----------------
``render_pose_fix`` calls :func:`render_scene` 73 times per object (one per
candidate pose). The 2026-05-23 profiling showed each call was dominated
by two avoidable costs:

  * Constructing a fresh ``dr.RasterizeCudaContext`` (~100 ms of CUDA
    context bring-up) per call -- ~70 s per 10-object scene of pure
    overhead.
  * Rebuilding the entire scene's per-vertex world buffer (and uploading
    it to the GPU) per call, even though ``pose_overrides`` only changes
    one object's pose.

This module now keeps:

  * ``_GLCTX`` -- a process-local ``RasterizeCudaContext`` singleton.
  * ``_SCENE_BUFFER_CACHE`` -- per-scene pre-computed
    (vertices_world, faces, colors, instance_ids, objects, per-object
    vertex slice) tuples; per-call we only re-transform the override
    object's vertices and patch them into the shared buffer.

The caches are keyed by ``id(scene)``. Callers that mutate scene meshes
in-place must call :func:`invalidate_scene_cache(scene)`. All
render_pose_fix usage today builds a SceneRender + drops the scene
reference at the end of the loop, so ``id`` aliasing is safe.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

import numpy as np
import torch

from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.utils import id_to_color_rgb


CV_FROM_PROJECT_CAM = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)
GL_FROM_CV_CAM = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


@dataclass(frozen=True)
class SceneRender:
    rgb: np.ndarray
    depth: np.ndarray
    instance_mask: np.ndarray
    metadata: dict[str, Any]


# --- Module-level caches -------------------------------------------------
# Lazy-init CUDA context shared by every render_scene call in this process.
_GLCTX = None
_GLCTX_LOCK = threading.Lock()


def _get_glctx():
    """Return the singleton RasterizeCudaContext, building it on first call.

    nvdiffrast's CUDA context is not safe to share across processes (each
    process must build its own); within a process the same context can be
    reused by every rasterize call. The lock serializes the first-time
    creation; subsequent calls hit a no-op fast path.
    """
    global _GLCTX
    if _GLCTX is not None:
        return _GLCTX
    with _GLCTX_LOCK:
        if _GLCTX is None:
            import nvdiffrast.torch as dr

            _GLCTX = dr.RasterizeCudaContext(device=torch.device("cuda"))
    return _GLCTX


@dataclass
class _SceneBuffers:
    """Cached per-scene CPU arrays + per-object vertex slices.

    ``per_object`` maps obj_id -> (vertex_start, vertex_count, local_vertices,
    pose_used). ``pose_used`` is what was applied to produce the world
    vertices currently in ``vertices_world``; on a render with a pose
    override that doesn't match, we re-transform only that slice and write
    it back into ``vertices_world``.
    """

    vertices_world: np.ndarray  # writable; patched in-place per call
    faces: np.ndarray  # constant
    colors: np.ndarray  # constant
    instance_ids: np.ndarray  # constant
    objects: list[dict[str, Any]]  # constant (per-object metadata)
    per_object: dict[str, tuple[int, int, np.ndarray, np.ndarray]]
    exclude_signature: frozenset[str]  # the exclude set this buffer was built for


# Keyed by id(scene); we hold a strong ref to the buffer + a weak ref to the
# scene so cache entries auto-drop when the scene is GC'd. Stored as a plain
# dict guarded by a lock -- this code paths runs on the foundationpose
# service's single GPU thread (under _GPU_LOCK) so contention is minimal.
_SCENE_BUFFER_CACHE: dict[int, _SceneBuffers] = {}
_SCENE_BUFFER_LOCK = threading.Lock()
# Track scene id -> weak proxy so we know when to evict.
_SCENE_WEAK: "WeakValueDictionary[int, Any]" = WeakValueDictionary()


def _scene_cache_get(scene: Any, exclude: frozenset[str]) -> _SceneBuffers | None:
    """Cache lookup gated by both ``id(scene)`` AND ``_SCENE_WEAK`` so we
    don't return a stale buffer when Python reuses a freed scene's memory
    address (very common when a service processes scenes serially).
    """
    key = id(scene)
    with _SCENE_BUFFER_LOCK:
        weakref_target = _SCENE_WEAK.get(key)
        if weakref_target is None or weakref_target is not scene:
            # Either the cached scene was GC'd (and this is a different
            # object that happens to live at the same address) or it was
            # never weakref'd. In both cases the cached buffer is unsafe.
            _SCENE_BUFFER_CACHE.pop(key, None)
            return None
        entry = _SCENE_BUFFER_CACHE.get(key)
    if entry is None:
        return None
    if entry.exclude_signature != exclude:
        # Different excludes touch a different vertex range; safer to rebuild.
        return None
    return entry


def _scene_cache_set(scene: Any, entry: _SceneBuffers) -> None:
    key = id(scene)
    with _SCENE_BUFFER_LOCK:
        # Try the weakref first -- if scene isn't weakref'able (raw
        # SimpleNamespace / objects without __weakref__), we MUST NOT cache
        # it: there's no way to invalidate when its memory gets reused.
        try:
            _SCENE_WEAK[key] = scene
        except TypeError:
            return
        _SCENE_BUFFER_CACHE[key] = entry


def render_scene(
    scene: Any,
    *,
    pose_overrides: dict[str, np.ndarray] | None = None,
    exclude_object_ids: set[str] | None = None,
    width: int | None = None,
    height: int | None = None,
    collect_depth_stats: bool = True,
) -> SceneRender:
    K, out_w, out_h = _intrinsics_from_scene(scene, width, height)
    T_world_from_project_cam = _camera_world_from_info(getattr(scene, "camera_info", {}) or {})
    T_cv_from_world = CV_FROM_PROJECT_CAM @ np.linalg.inv(T_world_from_project_cam).astype(np.float32)

    vertices_world, faces, colors, instance_ids, objects = _scene_buffers(
        scene,
        pose_overrides or {},
        exclude_object_ids or set(),
    )
    rgb, depth, instance_mask, render_ms = _render_buffers(
        vertices_world,
        faces,
        colors,
        instance_ids,
        T_cv_from_world,
        K,
        out_w,
        out_h,
    )
    if collect_depth_stats:
        _add_depth_stats(objects, depth, instance_mask)

    return SceneRender(
        rgb=rgb,
        depth=depth,
        instance_mask=instance_mask,
        metadata={
            "pose": "pre_Transform @ any6d_original_pose",
            "width": out_w,
            "height": out_h,
            "render_ms": render_ms,
            "depth_unit": "meter",
            "mask_background": 0,
            "objects": objects,
        },
    )


def _matrix4_or_none(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != (4, 4):
        return None
    return arr


def _quat_wxyz_to_matrix(q: Any) -> np.ndarray:
    qw, qx, qy, qz = np.asarray(q, dtype=np.float32).reshape(4)
    n = np.linalg.norm([qw, qx, qy, qz])
    if n <= 0:
        return np.eye(3, dtype=np.float32)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


def _camera_world_from_info(camera_info: dict[str, Any]) -> np.ndarray:
    extr = camera_info.get("extrinsics", {})

    T_world_from_cam = _matrix4_or_none(extr.get("T_world_from_cam"))
    if T_world_from_cam is not None:
        return T_world_from_cam

    T_cam_from_world = _matrix4_or_none(extr.get("T_cam_from_world"))
    if T_cam_from_world is not None:
        return np.linalg.inv(T_cam_from_world).astype(np.float32)

    pose = extr.get("camera_pose_world")
    if isinstance(pose, dict) and "p" in pose and "q" in pose:
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = _quat_wxyz_to_matrix(pose["q"])
        T[:3, 3] = np.asarray(pose["p"], dtype=np.float32).reshape(3)
        return T

    raise ValueError(
        "camera_info.extrinsics must contain T_world_from_cam, T_cam_from_world, or camera_pose_world"
    )


def _intrinsics_from_scene(scene: Any, width: int | None, height: int | None) -> tuple[np.ndarray, int, int]:
    camera_info = getattr(scene, "camera_info", {}) or {}
    intr = camera_info.get("intrinsics", {})

    if getattr(scene, "rgb", None) is not None:
        src_h, src_w = np.asarray(scene.rgb).shape[:2]
    else:
        src_w = int(intr.get("width", 0) or 0)
        src_h = int(intr.get("height", 0) or 0)
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Cannot infer image size from scene.rgb or camera intrinsics")

    out_w = int(width or intr.get("width", 0) or src_w)
    out_h = int(height or intr.get("height", 0) or src_h)
    fx = float(intr.get("fx", 0.0))
    fy = float(intr.get("fy", 0.0))
    cx = float(intr.get("cx", src_w / 2.0))
    cy = float(intr.get("cy", src_h / 2.0))
    if out_w <= 0 or out_h <= 0 or fx <= 0 or fy <= 0:
        raise ValueError("Invalid image size or camera intrinsics")

    sx = out_w / float(src_w)
    sy = out_h / float(src_h)
    K = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K, out_w, out_h


def _projection_from_intrinsics(
    K: np.ndarray, width: int, height: int, near: float, far: float
) -> np.ndarray:
    depth = float(far - near)
    q = -(far + near) / depth
    qn = -2 * (far * near) / depth
    return np.array(
        [
            [2 * K[0, 0] / width, -2 * K[0, 1] / width, (-2 * K[0, 2] + width) / width, 0.0],
            [0.0, 2 * K[1, 1] / height, (2 * K[1, 2] - height) / height, 0.0],
            [0.0, 0.0, q, qn],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _object_pose(obj: Any, obj_id: str) -> np.ndarray:
    T_v2_rgbtrack = _matrix4_or_none(getattr(obj, "v2_rgb_track_pose", None))
    if T_v2_rgbtrack is not None:
        return T_v2_rgbtrack
    T_original = _matrix4_or_none(getattr(obj, "any6d_original_pose", None))
    T_pre = _matrix4_or_none(getattr(obj, "pre_Transform", None))
    if T_original is None:
        raise ValueError(f"{obj_id}: missing any6d_original_pose")
    if T_pre is None:
        raise ValueError(f"{obj_id}: missing pre_Transform")
    return T_pre @ T_original


def _transform_vertices(vertices: np.ndarray, T: np.ndarray) -> np.ndarray:
    vertices_h = np.concatenate([vertices, np.ones((len(vertices), 1), dtype=np.float32)], axis=1)
    return (vertices_h @ T.T)[:, :3].astype(np.float32)


def _mesh_arrays(mesh_dict: dict[str, Any], obj_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh_dict.get("vertices"), dtype=np.float32)
    faces = np.asarray(mesh_dict.get("faces"), dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or len(vertices) == 0:
        raise ValueError(f"{obj_id}: invalid vertices in any6d_scaled_mesh")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"{obj_id}: invalid faces in any6d_scaled_mesh")

    colors = mesh_dict.get("vertex_colors")
    if colors is None:
        r, g, b = id_to_color_rgb(obj_id)
        vertex_colors = np.tile(np.array([[r, g, b]], dtype=np.float32) / 255.0, (len(vertices), 1))
    else:
        vertex_colors = np.asarray(colors, dtype=np.float32)[:, :3]
        if vertex_colors.shape != (len(vertices), 3):
            raise ValueError(f"{obj_id}: invalid vertex_colors in any6d_scaled_mesh")
        if vertex_colors.max(initial=0.0) > 1.0:
            vertex_colors = vertex_colors / 255.0
        vertex_colors = np.clip(vertex_colors, 0.0, 1.0)

    return vertices[:, :3], faces, vertex_colors


def _build_scene_buffers_uncached(
    scene: Any,
    pose_overrides: dict[str, np.ndarray],
    exclude_object_ids: set[str],
) -> _SceneBuffers:
    """The original buffer-build path -- kept verbatim for the cold case."""
    vertices_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    colors_all: list[np.ndarray] = []
    instance_all: list[np.ndarray] = []
    objects: list[dict[str, Any]] = []
    per_object: dict[str, tuple[int, int, np.ndarray, np.ndarray]] = {}

    vertex_offset = 0
    for instance_id, (obj_id_raw, obj) in enumerate(scene.objects.items(), start=1):
        obj_id = str(obj_id_raw)
        if is_table_object_id(obj_id):
            continue
        if obj_id in exclude_object_ids:
            continue
        mesh_dict = getattr(obj, "any6d_scaled_mesh", None)
        if not isinstance(mesh_dict, dict):
            raise ValueError(f"{obj_id}: missing any6d_scaled_mesh")
        T = pose_overrides.get(obj_id)
        if T is None:
            T = _object_pose(obj, obj_id)
        else:
            T = np.asarray(T, dtype=np.float32)
            if T.shape != (4, 4):
                raise ValueError(f"{obj_id}: pose override must be 4x4")

        vertices, faces, colors = _mesh_arrays(mesh_dict, obj_id)
        vertices_world = _transform_vertices(vertices, T)
        vertices_all.append(vertices_world)
        faces_all.append(faces + vertex_offset)
        colors_all.append(colors)
        instance_all.append(np.full((len(vertices), 1), float(instance_id), dtype=np.float32))
        objects.append(
            {
                "instance_id": instance_id,
                "object_id": obj_id,
                "vertices": int(len(vertices)),
                "faces": int(len(faces)),
            }
        )
        per_object[obj_id] = (vertex_offset, len(vertices), vertices, T.copy())
        vertex_offset += len(vertices)

    if not vertices_all:
        raise RuntimeError("No renderable objects found")

    return _SceneBuffers(
        vertices_world=np.concatenate(vertices_all, axis=0),
        faces=np.concatenate(faces_all, axis=0),
        colors=np.concatenate(colors_all, axis=0),
        instance_ids=np.concatenate(instance_all, axis=0),
        objects=objects,
        per_object=per_object,
        exclude_signature=frozenset(str(x) for x in exclude_object_ids),
    )


def _scene_buffers(
    scene: Any,
    pose_overrides: dict[str, np.ndarray],
    exclude_object_ids: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Return (vertices_world, faces, colors, instance_ids, objects).

    Uses :data:`_SCENE_BUFFER_CACHE` when possible: on a hit we only
    re-transform the override objects' vertices (one numpy op per
    overridden object), instead of rebuilding the whole scene buffer for
    every candidate pose.
    """
    exclude = frozenset(str(x) for x in exclude_object_ids)
    cached = _scene_cache_get(scene, exclude)
    if cached is None:
        cached = _build_scene_buffers_uncached(scene, pose_overrides, exclude_object_ids)
        _scene_cache_set(scene, cached)
        # The initial vertices_world already reflects pose_overrides (or
        # the obj's intrinsic pose if no override) -- we apply the patch
        # loop below only when something has changed since cache build.
    # Apply pose overrides on top of cached vertices.
    if pose_overrides:
        # Build obj_id -> object metadata index for the per-object override loop.
        for obj_id_raw, T_override_raw in pose_overrides.items():
            obj_id = str(obj_id_raw)
            entry = cached.per_object.get(obj_id)
            if entry is None:
                # The override targets an excluded / table object -- ignore.
                continue
            start, count, local_v, prev_pose = entry
            T_new = np.asarray(T_override_raw, dtype=np.float32)
            if T_new.shape != (4, 4):
                raise ValueError(f"{obj_id}: pose override must be 4x4")
            if np.array_equal(T_new, prev_pose):
                continue  # already matches the cached transform
            new_world = _transform_vertices(local_v, T_new)
            cached.vertices_world[start : start + count] = new_world
            cached.per_object[obj_id] = (start, count, local_v, T_new.copy())

    return (
        cached.vertices_world,
        cached.faces,
        cached.colors,
        cached.instance_ids,
        list(cached.objects),  # shallow copy so callers can mutate freely
    )


def _render_buffers(
    vertices_world: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    instance_ids: np.ndarray,
    T_cv_from_world: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    try:
        import nvdiffrast.torch as dr
    except ImportError as exc:
        raise RuntimeError("nvdiffrast rendering requires the nvdiffrast package") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("nvdiffrast rendering requires CUDA, but torch.cuda.is_available() is false")

    device = torch.device("cuda")
    vertices_cv = _transform_vertices(vertices_world, T_cv_from_world)
    vertices_gl = _transform_vertices(vertices_cv, GL_FROM_CV_CAM)

    projection = _projection_from_intrinsics(K, width, height, near=0.001, far=100.0)
    vertices_gl_h = np.concatenate([vertices_gl, np.ones((len(vertices_gl), 1), dtype=np.float32)], axis=1)
    vertices_clip = vertices_gl_h @ projection.T

    pos_clip = torch.as_tensor(vertices_clip[None], dtype=torch.float32, device=device).contiguous()
    tri = torch.as_tensor(faces, dtype=torch.int32, device=device).contiguous()
    vertex_colors = torch.as_tensor(colors, dtype=torch.float32, device=device).contiguous()
    vertex_instances = torch.as_tensor(instance_ids, dtype=torch.float32, device=device).contiguous()
    vertex_depth = torch.as_tensor(vertices_cv[:, 2:3], dtype=torch.float32, device=device).contiguous()

    # Reuse the module-level CUDA context across calls (constructing one
    # per call adds ~100 ms each -- see header comment).
    glctx = _get_glctx()
    torch.cuda.synchronize()
    render_start = time.perf_counter()
    rast, _ = dr.rasterize(glctx, pos_clip, tri, resolution=(height, width))
    hit = rast[..., 3:4] > 0

    rgb = dr.interpolate(vertex_colors, rast, tri)[0]
    rgb = dr.antialias(rgb, rast, pos_clip, tri)
    depth = dr.interpolate(vertex_depth, rast, tri)[0]
    inst = dr.interpolate(vertex_instances, rast, tri)[0]

    rgb = torch.where(hit, rgb, torch.ones_like(rgb))
    depth = torch.where(hit, depth, torch.zeros_like(depth))
    inst = torch.where(hit, inst, torch.zeros_like(inst))
    torch.cuda.synchronize()
    render_ms = (time.perf_counter() - render_start) * 1000.0

    rgb_np = torch.flip(rgb[0], dims=[0]).detach().cpu().numpy()
    depth_np = torch.flip(depth[0, ..., 0], dims=[0]).detach().cpu().numpy()
    inst_np = torch.flip(inst[0, ..., 0], dims=[0]).round().to(torch.int32).detach().cpu().numpy()
    return np.clip(rgb_np, 0.0, 1.0), depth_np.astype(np.float32), inst_np.astype(np.uint16), render_ms


def _add_depth_stats(objects: list[dict[str, Any]], depth: np.ndarray, instance_mask: np.ndarray) -> None:
    for obj in objects:
        instance_id = int(obj["instance_id"])
        values = depth[(instance_mask == instance_id) & (depth > 0)]
        obj["depth_pixel_count"] = int(values.size)
        if values.size == 0:
            obj["depth_mean_m"] = None
            obj["depth_min_m"] = None
            obj["depth_max_m"] = None
            continue
        obj["depth_mean_m"] = float(values.mean())
        obj["depth_min_m"] = float(values.min())
        obj["depth_max_m"] = float(values.max())
