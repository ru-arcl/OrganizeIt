#!/usr/bin/env python3
"""Dynamic dependency graph builder for teleport planning v2.

This module intentionally only builds the dependency graph. The solver that
consumes and updates it should live on top of this small surface:

    build_dependency_graph(scene, current_support, goal_support, current_transforms)

``current_transforms`` is optional and maps obj_id -> 4x4 world delta from the
original current scene to the object's current runtime pose.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class DependencyGraphConfig:
    table_z: float = 0.0
    rest_clearance: float = 0.0
    footprint_cell: float = 0.005
    footprint_min_cells: int = 4
    distance_3d_threshold: float = 0.01
    goal_access_clearance: float = 0.04
    support_contact_xy_radius: float = 0.012
    support_contact_z_min: float = -0.004
    support_contact_z_max: float = 0.012
    support_contact_min_points: int = 15
    support_contact_min_fraction: float = 0.001
    support_fallback_overlap_min_points: int = 10
    # When True the dependency graph is built from the observed point clouds ONLY,
    # dropping the RecGen-mesh-derived lift/goal blockers. Used as a fallback when
    # the normal (mesh + point-cloud) solve fails: a bad RecGen mesh (e.g. a
    # chopstick reconstructed absurdly long) injects spurious blockers that make the
    # search thrash, while the real partial cloud is still trustworthy.
    point_cloud_only: bool = False


@dataclass
class Buffer2DConfig:
    cell_size: float = 0.005
    yaw_step_deg: float = 15.0
    min_shift: float = 0.001
    min_clearance: float = 0.0


@dataclass
class DynamicSolverConfig:
    max_depth: int = 8
    max_steps: int = 64
    # max_steps bounds one branch, not the search. Backtracking over a wide
    # action set, each retry re-running a buffer-cell sweep, can grind for tens
    # of minutes before admitting defeat -- and a scene that does not solve
    # quickly is not going to solve at all. Give the whole search a wall clock.
    time_budget_s: float = 10.0
    buffer_cfg: Buffer2DConfig = field(
        default_factory=lambda: Buffer2DConfig(cell_size=0.02, yaw_step_deg=90.0, min_clearance=0.04)
    )
    # Last-resort deadlock breaker. When the search stalls with objects locked in a
    # mutual lift-block cycle -- typically a non-convex object (a monitor's panel
    # overhanging a keyboard) that reads as "stacked on" its neighbour -- allow one
    # cycle member to be forced to its goal so a plan (and video) still comes out.
    # Such a step may not pass the offline verifier and is meant for manual review.
    allow_forced: bool = False


_VOX_OFFSET = 1 << 19


def _as4(name: str, value: Any) -> np.ndarray:
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"{name}: expected 4x4, got {mat.shape}")
    return mat


def _apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def _aabb(points: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    return (float(mn[0]), float(mx[0]), float(mn[1]), float(mx[1]), float(mn[2]), float(mx[2]))


def _aabb_overlap_xy(
    a: Tuple[float, float, float, float, float, float],
    b: Tuple[float, float, float, float, float, float],
) -> bool:
    return (min(a[1], b[1]) > max(a[0], b[0])) and (min(a[3], b[3]) > max(a[2], b[2]))


def _xy_keys(points: np.ndarray, cell: float) -> np.ndarray:
    ij = np.floor(points[:, :2] / cell).astype(np.int64) + _VOX_OFFSET
    return np.unique((ij[:, 0] << 20) | ij[:, 1])


def _shared_cells(a: np.ndarray, b: np.ndarray) -> int:
    if a.size == 0 or b.size == 0:
        return 0
    return int(np.intersect1d(a, b, assume_unique=True).size)


def _norm_pairs(pairs: Optional[List]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in pairs or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"support edge must be a 2-item list/tuple, got {item!r}")
        out.append((str(item[0]), str(item[1])))
    return out


def _min_distance_leq(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
    distances, _ = cKDTree(b).query(a, k=1)
    return bool(float(distances.min()) <= threshold)


def _xy_points(name: str, points: Any) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError(f"{name}: expected non-empty Nx2 footprint, got {arr.shape}")
    return arr


def _xy_grid_indices(
    points: np.ndarray,
    table_bounds: Tuple[float, float, float, float],
    cell_size: float,
    *,
    strict: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    xmin, xmax, ymin, ymax = table_bounds
    width = int(np.ceil((xmax - xmin) / cell_size)) + 1
    height = int(np.ceil((ymax - ymin) / cell_size)) + 1
    ix = np.floor((points[:, 0] - xmin) / cell_size).astype(np.int32)
    iy = np.floor((points[:, 1] - ymin) / cell_size).astype(np.int32)
    outside = (ix < 0) | (ix >= width) | (iy < 0) | (iy >= height)
    if strict and np.any(outside):
        return None
    ix = np.clip(ix, 0, width - 1)
    iy = np.clip(iy, 0, height - 1)
    pixels = np.unique(np.column_stack((ix, iy)), axis=0).astype(np.int32)
    hull = cv2.convexHull(pixels.reshape(-1, 1, 2)).reshape(-1, 2)
    if len(hull) < 3:
        return pixels[:, 0], pixels[:, 1]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    filled_iy, filled_ix = np.nonzero(mask)
    return filled_ix.astype(np.int32), filled_iy.astype(np.int32)


def _se2_about_point(dx: float, dy: float, dyaw: float, center_xy: np.ndarray) -> np.ndarray:
    c = float(np.cos(dyaw))
    s = float(np.sin(dyaw))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    center = np.asarray(center_xy, dtype=np.float64)
    trans = center + np.array([dx, dy], dtype=np.float64) - rot @ center
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = rot
    out[:2, 2] = trans
    return out


def _se2_to_se3(se2: np.ndarray) -> np.ndarray:
    mat = np.asarray(se2, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"expected 3x3 SE(2), got {mat.shape}")
    out = np.eye(4, dtype=np.float64)
    out[0, 0] = mat[0, 0]
    out[0, 1] = mat[0, 1]
    out[1, 0] = mat[1, 0]
    out[1, 1] = mat[1, 1]
    out[0, 3] = mat[0, 2]
    out[1, 3] = mat[1, 2]
    return out


def find_buffer_se2(
    *,
    table_bounds: Tuple[float, float, float, float],
    occupied_footprints: List[np.ndarray],
    moving_footprint: np.ndarray,
    prefer_xy: Optional[Tuple[float, float]] = None,
    cfg: Optional[Buffer2DConfig] = None,
) -> Optional[np.ndarray]:
    """Find a free table placement for a 2D footprint.

    Inputs are pure 2D world/table-frame footprints. ``moving_footprint`` is the
    object's current footprint. ``occupied_footprints`` should already exclude
    the moving object and include any extra reserved goal footprints.

    Returns a 3x3 SE(2) matrix that maps ``moving_footprint`` from its current
    xy pose into the selected buffer xy pose. Returns None if no free placement
    is found.
    """
    cfg = cfg or Buffer2DConfig()
    if cfg.cell_size <= 0.0:
        raise ValueError("Buffer2DConfig.cell_size must be positive")
    if cfg.yaw_step_deg <= 0.0:
        raise ValueError("Buffer2DConfig.yaw_step_deg must be positive")

    xmin, xmax, ymin, ymax = map(float, table_bounds)
    if not (xmin < xmax and ymin < ymax):
        raise ValueError(f"invalid table_bounds: {table_bounds!r}")

    mover = _xy_points("moving_footprint", moving_footprint)
    width = int(np.ceil((xmax - xmin) / cfg.cell_size)) + 1
    height = int(np.ceil((ymax - ymin) / cfg.cell_size)) + 1
    occupied_grid = np.zeros((height, width), dtype=bool)
    for i, footprint in enumerate(occupied_footprints):
        pts = _xy_points(f"occupied_footprints[{i}]", footprint)
        occupied_idx = _xy_grid_indices(pts, table_bounds, cfg.cell_size, strict=False)
        if occupied_idx is not None:
            occupied_grid[occupied_idx[1], occupied_idx[0]] = True

    free = np.where(occupied_grid, 0, 255).astype(np.uint8)
    clearance_map = cv2.distanceTransform(free, cv2.DIST_L2, 3) * float(cfg.cell_size)

    current_center = mover.mean(axis=0)
    rel = mover - current_center
    anchor = np.asarray(prefer_xy if prefer_xy is not None else current_center, dtype=np.float64)
    if anchor.shape != (2,):
        raise ValueError(f"prefer_xy must be length 2, got {anchor.shape}")

    yaw_count = max(1, int(np.ceil(360.0 / cfg.yaw_step_deg)))
    yaws = np.arange(yaw_count, dtype=np.float64) * np.deg2rad(cfg.yaw_step_deg)
    best_score: Optional[Tuple[float, float, float, float]] = None
    best_se2: Optional[np.ndarray] = None
    for dyaw in yaws:
        c = float(np.cos(dyaw))
        s = float(np.sin(dyaw))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        rotated = (rot @ rel.T).T
        mn = rotated.min(axis=0)
        mx = rotated.max(axis=0)

        cx0 = xmin - mn[0]
        cx1 = xmax - mx[0]
        cy0 = ymin - mn[1]
        cy1 = ymax - mx[1]
        if cx0 > cx1 or cy0 > cy1:
            continue

        xs = np.arange(cx0, cx1 + 0.5 * cfg.cell_size, cfg.cell_size, dtype=np.float64)
        ys = np.arange(cy0, cy1 + 0.5 * cfg.cell_size, cfg.cell_size, dtype=np.float64)

        # Candidate centres step by exactly one cell, so a candidate's occupied
        # cells are the base placement's cells shifted by whole cells. Rasterize
        # the footprint once per yaw and index by integers, instead of
        # re-projecting every one of the object's (often ~18k) points at every
        # one of the (often thousands of) candidate placements -- that cost was
        # seconds per buffer search, and the search needs many.
        base_idx = _xy_grid_indices(rotated + np.array([cx0, cy0]), (xmin, xmax, ymin, ymax), cfg.cell_size)
        if base_idx is None:
            continue
        base_ix, base_iy = base_idx

        for ky, cy in enumerate(ys):
            for kx, cx in enumerate(xs):
                center = np.array([cx, cy], dtype=np.float64)
                delta = center - current_center
                if abs(delta[0]) < cfg.min_shift and abs(delta[1]) < cfg.min_shift and abs(dyaw) < 1e-12:
                    continue
                ix = base_ix + kx
                iy = base_iy + ky
                if np.any(ix >= width) or np.any(iy >= height):
                    continue
                if np.any(occupied_grid[iy, ix]):
                    continue
                clearance = max(
                    0.0,
                    float(clearance_map[iy, ix].min()) - np.sqrt(2.0) * cfg.cell_size,
                )
                edge_clearance = float(
                    min(
                        cx + mn[0] - xmin,
                        xmax - (cx + mx[0]),
                        cy + mn[1] - ymin,
                        ymax - (cy + mx[1]),
                    )
                )
                if min(clearance, edge_clearance) < cfg.min_clearance:
                    continue
                anchor_dist = float(((center - anchor) ** 2).sum())
                se2 = _se2_about_point(float(delta[0]), float(delta[1]), float(dyaw), current_center)
                score = (min(clearance, edge_clearance), edge_clearance, clearance, -anchor_dist)
                if best_score is None or score > best_score:
                    best_score = score
                    best_se2 = se2

    return best_se2


def _effective_deps(
    deps: Dict[str, List[str]],
    *,
    arrived: Set[str],
    departed: Set[str],
) -> Set[str]:
    out = set(deps["dep_goal_occupy"])
    out.update(d for d in deps["dep_depart"] if d not in departed)
    out.update(d for d in deps["dep_goal_support"] if d not in arrived)
    return out


def _ready_objects(
    graph: Dict[str, Dict[str, List[str]]],
    *,
    arrived: Set[str],
    departed: Set[str],
) -> List[str]:
    ready = []
    for obj_id, deps in graph.items():
        if obj_id in arrived:
            continue
        if not _effective_deps(deps, arrived=arrived, departed=departed):
            ready.append(obj_id)
    return sorted(ready)


def _first_cycle(
    graph: Dict[str, Dict[str, List[str]]],
    *,
    arrived: Set[str],
    departed: Set[str],
) -> Optional[List[str]]:
    adj = {
        obj_id: sorted(d for d in _effective_deps(deps, arrived=arrived, departed=departed) if d in graph)
        for obj_id, deps in graph.items()
        if obj_id not in arrived
    }
    visited: Set[str] = set()
    on_stack: Set[str] = set()
    stack: List[str] = []

    def dfs(obj_id: str) -> Optional[List[str]]:
        visited.add(obj_id)
        on_stack.add(obj_id)
        stack.append(obj_id)
        for dep in adj.get(obj_id, []):
            if dep not in adj:
                continue
            if dep not in visited:
                found = dfs(dep)
                if found is not None:
                    return found
            elif dep in on_stack:
                start = stack.index(dep)
                return stack[start:] + [dep]
        stack.pop()
        on_stack.remove(obj_id)
        return None

    for obj_id in sorted(adj):
        if obj_id not in visited:
            found = dfs(obj_id)
            if found is not None:
                return found
    return None


def _bufferable_cycle_edges(
    graph: Dict[str, Dict[str, List[str]]],
    cycle: List[str],
) -> List[Tuple[str, str]]:
    edges: List[Tuple[str, str]] = []
    for reserved_obj_id, buffer_obj_id in zip(cycle[:-1], cycle[1:]):
        deps = graph[reserved_obj_id]
        if buffer_obj_id in deps["dep_goal_occupy"] or buffer_obj_id in deps["dep_depart"]:
            edges.append((reserved_obj_id, buffer_obj_id))
    return edges


def _state_key(
    current_transforms: Dict[str, np.ndarray],
    arrived: Set[str],
    departed: Set[str],
) -> Tuple:
    pose_key = tuple(
        (obj_id, tuple(np.round(np.asarray(transform, dtype=np.float64).reshape(-1), 3)))
        for obj_id, transform in sorted(current_transforms.items())
    )
    return (tuple(sorted(arrived)), tuple(sorted(departed)), pose_key)


def _object_color(obj_id: str) -> Tuple[int, int, int]:
    digest = hashlib.md5(str(obj_id).encode("utf-8")).digest()
    hue = int(digest[0]) % 180
    hsv = np.uint8([[[hue, 150, 230]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _world_to_pixel(
    points_xy: np.ndarray,
    table_bounds: Tuple[float, float, float, float],
    image_size: int,
    margin: int,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = table_bounds
    sx = (image_size - 2 * margin) / max(xmax - xmin, 1e-9)
    sy = (image_size - 2 * margin) / max(ymax - ymin, 1e-9)
    scale = min(sx, sy)
    pts = np.asarray(points_xy, dtype=np.float64)
    pix = np.empty((pts.shape[0], 2), dtype=np.int32)
    pix[:, 0] = np.round(margin + (pts[:, 0] - xmin) * scale).astype(np.int32)
    pix[:, 1] = np.round(margin + (ymax - pts[:, 1]) * scale).astype(np.int32)
    return pix


def load_support_graphs(scene_dir: Path) -> Tuple[List, List]:
    current_path = scene_dir / "current_support_graph.json"
    goal_path = scene_dir / "support_graph.json"
    current_support = json.loads(current_path.read_text(encoding="utf-8")) if current_path.exists() else []
    goal_support = json.loads(goal_path.read_text(encoding="utf-8")) if goal_path.exists() else []
    return current_support, goal_support
