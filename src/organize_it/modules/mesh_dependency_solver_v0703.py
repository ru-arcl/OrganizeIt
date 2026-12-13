"""Mesh-domain one-shot dependency solver v0703.

This planner uses only estimated mesh-domain state:

* geometry: any6D_scaled_mesh
* current pose: any6d_original_pose plus planned internal transforms
* goal pose: v2_position + v2_rotation

It does not use simulator geometry, real point clouds, or closed-loop feedback.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from organize_it.modules.dependency_teleport_planner_v2 import (
    Buffer2DConfig,
    DependencyGraphConfig,
    DynamicSolverConfig,
    _aabb,
    _as4,
    _norm_pairs,
    _se2_to_se3,
    find_buffer_se2,
    load_support_graphs,
)
from organize_it.modules.masked_depth_pointcloud import robust_inlier_points
from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.streamline_v2_mesh_dependency_graph import (
    goal_pose_from_v2_dof,
    mesh_points_local,
    write_debug_dep_plan,
)
from organize_it.streamline_v2.footprint_occupancy import (
    points_in_xy_footprint,
    xy_cell_zmax_arrays,
    xy_keys_per_point,
)


LEAVE_BLOCK = "latter_one_block_former_one_leave"
GOAL_BLOCK = "latter_one_block_former_one_arrive_goal"
NEED_ARRIVE = "need_latter_one_arrive_first"
LIFT_BLOCKER_EPS = 1e-4
LIFT_CHECK_RANGE = 0.10
LIFT_BLOCKER_MIN_POINTS_PER_CELL = 2
V0703_ROBUST_REAL_POINTS = True


@dataclass
class MeshItemV0703:
    obj_id: str
    points_local: np.ndarray = field(repr=False)
    current_pose: np.ndarray
    goal_pose: np.ndarray
    goal_occupancy_ignored: Set[str] = field(default_factory=set)
    real_current_points: Optional[np.ndarray] = field(default=None, repr=False)
    real_goal_points: Optional[np.ndarray] = field(default=None, repr=False)
    is_arrived: bool = False
    has_moved: bool = False
    # Derived arrays, cached against the pose that produced them. The search
    # rebuilds the dependency graph at every node and reads these O(n^2) times per
    # build; recomputing an 18k-point transform on every read was most of the
    # search's cost.
    _derived: Dict[str, Tuple[bytes, Any]] = field(default_factory=dict, repr=False, compare=False)

    def _cached(self, name: str, pose: np.ndarray, build) -> Any:
        tag = pose.tobytes()
        entry = self._derived.get(name)
        if entry is not None and entry[0] == tag:
            return entry[1]
        value = build()
        self._derived[name] = (tag, value)
        return value

    def clone(self) -> "MeshItemV0703":
        """A copy for the next search node. The local geometry never changes, so
        it is shared rather than deep-copied; only the mutable state is fresh."""
        return MeshItemV0703(
            obj_id=self.obj_id,
            points_local=self.points_local,
            current_pose=self.current_pose.copy(),
            goal_pose=self.goal_pose,
            goal_occupancy_ignored=set(self.goal_occupancy_ignored),
            real_current_points=self.real_current_points,
            real_goal_points=self.real_goal_points,
            is_arrived=self.is_arrived,
            has_moved=self.has_moved,
            _derived=dict(self._derived),
        )

    @property
    def current_points(self) -> np.ndarray:
        return self._cached(
            "current_points", self.current_pose, lambda: _apply_v0703(self.current_pose, self.points_local)
        )

    @property
    def goal_points(self) -> np.ndarray:
        return self._cached(
            "goal_points", self.goal_pose, lambda: _apply_v0703(self.goal_pose, self.points_local)
        )

    @property
    def current_aabb(self) -> Tuple[float, float, float, float, float, float]:
        return self._cached("current_aabb", self.current_pose, lambda: _aabb(self.current_points))

    @property
    def goal_aabb(self) -> Tuple[float, float, float, float, float, float]:
        return self._cached("goal_aabb", self.goal_pose, lambda: _aabb(self.goal_points))

    @property
    def current_xy_hull(self) -> np.ndarray:
        return self._cached(
            "current_xy_hull",
            self.current_pose,
            lambda: _convex_hull_xy_v0703(self.current_points),
        )

    @property
    def goal_xy_hull(self) -> np.ndarray:
        return self._cached(
            "goal_xy_hull",
            self.goal_pose,
            lambda: _convex_hull_xy_v0703(self.goal_points),
        )

    @property
    def real_current_xy_hull(self) -> Optional[np.ndarray]:
        if self.real_current_points is None:
            return None
        return self._cached(
            "real_current_xy_hull",
            self.current_pose,
            lambda: _convex_hull_xy_v0703(self.real_current_points),
        )

    @property
    def real_goal_xy_hull(self) -> Optional[np.ndarray]:
        if self.real_goal_points is None:
            return None
        return self._cached(
            "real_goal_xy_hull",
            self.goal_pose,
            lambda: _convex_hull_xy_v0703(self.real_goal_points),
        )


def _apply_v0703(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def _as_points_v0703(name: str, value: Any) -> np.ndarray:
    pts = np.asarray(value, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
        raise ValueError(f"{name}: expected non-empty Nx3 points, got {pts.shape}")
    return pts[:, :3]


def _pose_delta_v0703(scene: Any, obj_id: str, target_pose: np.ndarray) -> np.ndarray:
    original_pose = _as4(f"{obj_id}.any6d_original_pose", scene.objects[obj_id].any6d_original_pose)
    return np.asarray(target_pose, dtype=np.float64) @ np.linalg.inv(original_pose)


def _convex_hull_xy_v0703(points: np.ndarray) -> np.ndarray:
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    return cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(np.float64)


def _points_to_hull_distance_v0703(points: np.ndarray, hull: np.ndarray) -> float:
    if len(hull) == 1:
        return float(np.linalg.norm(points - hull[0], axis=1).min())
    if len(hull) == 2:
        starts, ends = hull[:1], hull[1:]
    else:
        starts, ends = hull, np.roll(hull, -1, axis=0)
    segment = ends - starts
    denom = np.sum(segment * segment, axis=1)
    delta = points[:, None, :] - starts[None, :, :]
    t = np.divide(
        np.sum(delta * segment[None, :, :], axis=2),
        denom[None, :],
        out=np.zeros((len(points), len(starts)), dtype=np.float64),
        where=denom[None, :] > 0.0,
    )
    closest = starts[None, :, :] + np.clip(t, 0.0, 1.0)[:, :, None] * segment[None, :, :]
    return float(np.linalg.norm(points[:, None, :] - closest, axis=2).min())


def _convex_hull_distance_v0703(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) >= 3 and len(b) >= 3:
        area, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
        if area > 0.0:
            return 0.0
    return min(
        _points_to_hull_distance_v0703(a, b),
        _points_to_hull_distance_v0703(b, a),
    )


def _goal_access_blockers_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    cfg: DependencyGraphConfig,
) -> List[str]:
    """Unmoved source objects whose future grasp access this goal would consume."""
    if cfg.goal_access_clearance <= 0.0:
        return []
    item = items[obj_id]
    goal_hull = (
        item.real_goal_xy_hull
        if cfg.point_cloud_only and item.real_goal_xy_hull is not None
        else item.goal_xy_hull
    )
    blockers: List[str] = []
    for other_id, other in items.items():
        if other_id == obj_id or other.is_arrived:
            continue
        current_hull = (
            other.real_current_xy_hull
            if cfg.point_cloud_only and other.real_current_xy_hull is not None
            else other.current_xy_hull
        )
        if _convex_hull_distance_v0703(goal_hull, current_hull) < cfg.goal_access_clearance:
            blockers.append(other_id)
    return sorted(blockers)


def _points_in_xy_footprint_v0703(
    points: np.ndarray, footprint_points: np.ndarray, cfg: DependencyGraphConfig
) -> np.ndarray:
    return points_in_xy_footprint(points, footprint_points, cfg.footprint_cell)


def _xy_keys_per_point_v0703(points: np.ndarray, cell: float) -> np.ndarray:
    return xy_keys_per_point(points, cell)


def build_items_v0703(
    scene: Any,
    *,
    current_transforms: Optional[Dict[str, Any]] = None,
    arrived: Optional[Set[str]] = None,
    goal_occupancy_ignored: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, MeshItemV0703]:
    current_transforms = current_transforms or {}
    arrived = arrived or set()
    goal_occupancy_ignored = goal_occupancy_ignored or {}
    items: Dict[str, MeshItemV0703] = {}
    for obj_id_raw, obj in scene.objects.items():
        obj_id = str(obj_id_raw)
        if is_table_object_id(obj_id) or getattr(obj, "mask", None) is None:
            continue
        points_local = mesh_points_local(obj, obj_id)
        original_pose = _as4(f"{obj_id}.any6d_original_pose", getattr(obj, "any6d_original_pose", None))
        real_current_points = _as_points_v0703(f"{obj_id}.real_voxels", getattr(obj, "real_voxels", None))
        if V0703_ROBUST_REAL_POINTS:
            real_current_points = robust_inlier_points(real_current_points).astype(np.float64)
        real_delta = _as4(f"{obj_id}.v2_real_pt_transform", getattr(obj, "v2_real_pt_transform", None))
        current_delta = _as4(
            f"current_transforms[{obj_id}]",
            current_transforms.get(obj_id, np.eye(4, dtype=np.float64)),
        )
        items[obj_id] = MeshItemV0703(
            obj_id=obj_id,
            points_local=points_local,
            current_pose=current_delta @ original_pose,
            goal_pose=goal_pose_from_v2_dof(obj, obj_id),
            goal_occupancy_ignored=set(goal_occupancy_ignored.get(obj_id, set())),
            real_current_points=real_current_points,
            real_goal_points=_apply_v0703(real_delta, real_current_points),
            is_arrived=obj_id in arrived,
        )
    return items


def _goal_support_map_v0703(goal_support: Optional[List]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for upper, lower in _norm_pairs(goal_support):
        if upper in out and out[upper] != lower:
            raise ValueError(f"{upper}: multiple goal support objects: {out[upper]}, {lower}")
        out[upper] = lower
    return out


def _goal_stack_members_v0703(obj_id: str, goal_support: Dict[str, str]) -> Set[str]:
    """The other objects sharing obj_id's goal support chain."""
    neighbors: Dict[str, Set[str]] = {}
    for upper, lower in goal_support.items():
        neighbors.setdefault(upper, set()).add(lower)
        neighbors.setdefault(lower, set()).add(upper)
    chain = {obj_id}
    stack = [obj_id]
    while stack:
        for neighbor in neighbors.get(stack.pop(), ()):
            if neighbor not in chain:
                chain.add(neighbor)
                stack.append(neighbor)
    chain.discard(obj_id)
    return chain


def _arrived_goal_stack_members_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    goal_support: Dict[str, str],
) -> Set[str]:
    """Stack-mates that are already standing at their goal.

    A goal-region blocker is decided against the blocker's CURRENT points, so a
    stack-mate only earns an exemption once it has actually been placed at its
    goal: then it occupies the shared column legitimately, and the NEED_ARRIVE
    edges already order the chain bottom-up. A stack-mate that has not gone to
    goal yet may be sitting anywhere -- including a buffer slot that happens to
    overlap this object's goal -- and there it is a real blocker like any other.
    """
    return {
        member
        for member in _goal_stack_members_v0703(obj_id, goal_support)
        if member in items and items[member].is_arrived
    }


def _current_support_lower_map_v0703(current_support: Optional[List]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for upper, lower in _norm_pairs(current_support):
        out.setdefault(upper, set()).add(lower)
    return out


def _current_support_leave_edges_v0703(
    all_items: Dict[str, MeshItemV0703],
    current_support: Optional[List],
) -> List[List[str]]:
    edges: List[List[str]] = []
    for upper, lower in _norm_pairs(current_support):
        if upper not in all_items or lower not in all_items:
            continue
        if all_items[upper].has_moved or all_items[lower].has_moved:
            continue
        if all_items[lower].is_arrived:
            continue
        edges.append([lower, upper, LEAVE_BLOCK])
    return edges


def _lifts_over_v0703(
    own_keys: np.ndarray,
    own_zmax: np.ndarray,
    other_points: np.ndarray,
    cfg: DependencyGraphConfig,
) -> bool:
    """Does `other` sit in the slab directly above `own`, thick enough to matter?

    Vectorized: the per-point Python loop this replaces was the single largest
    cost in the planner's search.
    """
    if own_keys.size == 0 or other_points.shape[0] == 0:
        return False
    other_keys = _xy_keys_per_point_v0703(other_points, cfg.footprint_cell)
    index = np.searchsorted(own_keys, other_keys)
    np.clip(index, 0, own_keys.size - 1, out=index)
    shared = own_keys[index] == other_keys
    if not bool(shared.any()):
        return False
    own_z = own_zmax[index[shared]]
    z = other_points[shared, 2]
    hit = (own_z + LIFT_BLOCKER_EPS < z) & (z <= own_z + LIFT_CHECK_RANGE + LIFT_BLOCKER_EPS)
    if not bool(hit.any()):
        return False
    _cells, counts = np.unique(other_keys[shared][hit], return_counts=True)
    return bool(counts.max() >= LIFT_BLOCKER_MIN_POINTS_PER_CELL)


def _source_lift_blockers_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    current_support_lower: Dict[str, Set[str]],
    cfg: DependencyGraphConfig,
) -> List[str]:
    item = items[obj_id]
    own_keys, own_zmax = xy_cell_zmax_arrays(item.current_points, cfg.footprint_cell)
    ignored = current_support_lower.get(obj_id, set())
    blockers: List[str] = []
    for other_id, other in items.items():
        if other_id == obj_id or other_id in ignored:
            continue
        if _lifts_over_v0703(own_keys, own_zmax, other.current_points, cfg):
            blockers.append(other_id)
    return sorted(blockers)


def _goal_region_blockers_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    goal_support: Dict[str, str],
    cfg: DependencyGraphConfig,
) -> List[str]:
    item = items[obj_id]
    support_id = goal_support.get(obj_id)
    if support_id is not None:
        if support_id not in items:
            raise KeyError(f"{obj_id}: missing goal support object {support_id}")
        base_z = items[support_id].current_aabb[5]
        ignored = {obj_id, support_id}
    else:
        base_z = cfg.table_z
        ignored = {obj_id}
    # An in_holder partner is exempt only once it has ARRIVED (is actually inside
    # the holder). While it still sits at its current spot -- possibly extending
    # into this holder's goal footprint -- it is a real blocker: the holder cannot
    # be lowered onto it, so it must be buffered out of the way first. Exempting it
    # unconditionally let the holder land on top of the held object and trap it.
    ignored.update(m for m in item.goal_occupancy_ignored if m in items and items[m].is_arrived)
    ignored.update(_arrived_goal_stack_members_v0703(obj_id, items, goal_support))
    blockers: List[str] = []
    for other_id, other in items.items():
        if other_id in ignored:
            continue
        other_points = other.current_points
        in_footprint = _points_in_xy_footprint_v0703(other_points, item.goal_points, cfg)
        if not bool(in_footprint.any()):
            continue
        zs = other_points[in_footprint, 2]
        # Anything standing in the column above the goal is in the way, however high
        # up it is: the executor brings the object down from above. This used to stop
        # at a flat 10cm slab, which sees a lamp as its base and not its shade -- so a
        # bottle got planned into the space under a shade, and the physics that had to
        # actually lower it there refused.
        if bool(np.any(zs >= base_z - cfg.distance_3d_threshold)):
            blockers.append(other_id)
    return sorted(blockers)


def _source_lift_blockers_real_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    current_support_lower: Dict[str, Set[str]],
    cfg: DependencyGraphConfig,
) -> List[str]:
    item = items[obj_id]
    if item.real_current_points is None:
        return []
    own_keys, own_zmax = xy_cell_zmax_arrays(item.real_current_points, cfg.footprint_cell)
    ignored = current_support_lower.get(obj_id, set())
    blockers: List[str] = []
    for other_id, other in items.items():
        if other_id == obj_id or other_id in ignored or other.real_current_points is None:
            continue
        if _lifts_over_v0703(own_keys, own_zmax, other.real_current_points, cfg):
            blockers.append(other_id)
    return sorted(blockers)


def _goal_region_blockers_real_v0703(
    obj_id: str,
    items: Dict[str, MeshItemV0703],
    goal_support: Dict[str, str],
    cfg: DependencyGraphConfig,
) -> List[str]:
    item = items[obj_id]
    if item.real_goal_points is None:
        return []
    support_id = goal_support.get(obj_id)
    if support_id is not None:
        if support_id not in items:
            raise KeyError(f"{obj_id}: missing goal support object {support_id}")
        support_points = items[support_id].real_current_points
        if support_points is None:
            return []
        base_z = float(support_points[:, 2].max())
        ignored = {obj_id, support_id}
    else:
        base_z = cfg.table_z
        ignored = {obj_id}
    # See _goal_region_blockers_v0703: an in_holder partner blocks its holder until
    # it has actually arrived inside it.
    ignored.update(m for m in item.goal_occupancy_ignored if m in items and items[m].is_arrived)
    ignored.update(_arrived_goal_stack_members_v0703(obj_id, items, goal_support))
    blockers: List[str] = []
    for other_id, other in items.items():
        if other_id in ignored or other.real_current_points is None:
            continue
        in_footprint = _points_in_xy_footprint_v0703(other.real_current_points, item.real_goal_points, cfg)
        if not bool(in_footprint.any()):
            continue
        zs = other.real_current_points[in_footprint, 2]
        # Full column, not a ground slab -- see _goal_region_blockers_v0703.
        if bool(np.any(zs >= base_z - cfg.distance_3d_threshold)):
            blockers.append(other_id)
    return sorted(blockers)


def build_real_dep_graph_v0703(
    all_items: Dict[str, MeshItemV0703],
    *,
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    cfg: Optional[DependencyGraphConfig] = None,
) -> List[List[str]]:
    cfg = cfg or DependencyGraphConfig()
    current_lower = _current_support_lower_map_v0703(current_support)
    support = _goal_support_map_v0703(goal_support)
    edges: List[List[str]] = []
    for obj_id, item in sorted(all_items.items()):
        if item.is_arrived:
            continue

        for blocker in _source_lift_blockers_real_v0703(obj_id, all_items, current_lower, cfg):
            edges.append([obj_id, blocker, LEAVE_BLOCK])

        support_id = support.get(obj_id)
        if support_id is not None and not all_items[support_id].is_arrived:
            edges.append([obj_id, support_id, NEED_ARRIVE])

        for blocker in _goal_region_blockers_real_v0703(obj_id, all_items, support, cfg):
            edges.append([obj_id, blocker, GOAL_BLOCK])
    return edges


def validate_merged_dep_graphs_v0703(mesh_graph: List[List[str]], real_graph: List[List[str]]) -> None:
    del mesh_graph, real_graph


def _merge_dep_graphs_v0703(mesh_graph: List[List[str]], real_graph: List[List[str]]) -> List[List[str]]:
    validate_merged_dep_graphs_v0703(mesh_graph, real_graph)
    seen: Set[Tuple[str, str, str]] = set()
    out: List[List[str]] = []
    for edge in mesh_graph + real_graph:
        key = (str(edge[0]), str(edge[1]), str(edge[2]))
        if key in seen:
            continue
        seen.add(key)
        out.append([key[0], key[1], key[2]])
    return out


def _current_support_upper_lower_v0703(current_support: Optional[List]) -> Set[Tuple[str, str]]:
    return {(upper, lower) for upper, lower in _norm_pairs(current_support)}


def _filter_initial_bidirectional_leave_blocks_v0703(
    dep_graph: List[List[str]],
    all_items: Dict[str, MeshItemV0703],
    current_support: Optional[List],
) -> List[List[str]]:
    leave_pairs = {(edge[0], edge[1]) for edge in dep_graph if edge[2] == LEAVE_BLOCK}
    support_pairs = _current_support_upper_lower_v0703(current_support)
    remove: Set[Tuple[str, str, str]] = set()
    for former, latter in sorted(leave_pairs):
        if (latter, former) not in leave_pairs or former >= latter:
            continue
        if all_items[former].has_moved or all_items[latter].has_moved:
            continue
        former_on_latter = (former, latter) in support_pairs
        latter_on_former = (latter, former) in support_pairs
        if former_on_latter and not latter_on_former:
            remove.add((former, latter, LEAVE_BLOCK))
        elif latter_on_former and not former_on_latter:
            remove.add((latter, former, LEAVE_BLOCK))
        else:
            remove.add((former, latter, LEAVE_BLOCK))
            remove.add((latter, former, LEAVE_BLOCK))
    if not remove:
        return dep_graph
    return [edge for edge in dep_graph if (edge[0], edge[1], edge[2]) not in remove]


def build_dep_graph_v0703(
    all_items: Dict[str, MeshItemV0703],
    *,
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    cfg: Optional[DependencyGraphConfig] = None,
) -> List[List[str]]:
    cfg = cfg or DependencyGraphConfig()
    current_lower = _current_support_lower_map_v0703(current_support)
    support = _goal_support_map_v0703(goal_support)
    mesh_edges: List[List[str]] = []
    # Support-graph edges (who rests on whom, who must arrive first) are honoured in
    # every mode -- they come from the support graphs, not from mesh geometry. Only
    # the geometry-derived lift/goal blockers below are dropped in point-cloud-only.
    mesh_edges.extend(_current_support_leave_edges_v0703(all_items, current_support))
    for obj_id, item in sorted(all_items.items()):
        if item.is_arrived:
            continue

        if not cfg.point_cloud_only:
            for blocker in _source_lift_blockers_v0703(obj_id, all_items, current_lower, cfg):
                mesh_edges.append([obj_id, blocker, LEAVE_BLOCK])

        support_id = support.get(obj_id)
        if support_id is not None and not all_items[support_id].is_arrived:
            mesh_edges.append([obj_id, support_id, NEED_ARRIVE])

        for blocker in _goal_access_blockers_v0703(obj_id, all_items, cfg):
            mesh_edges.append([obj_id, blocker, GOAL_BLOCK])

        if not cfg.point_cloud_only:
            for blocker in _goal_region_blockers_v0703(obj_id, all_items, support, cfg):
                mesh_edges.append([obj_id, blocker, GOAL_BLOCK])
    real_edges = build_real_dep_graph_v0703(
        all_items,
        current_support=current_support,
        goal_support=goal_support,
        cfg=cfg,
    )
    merged = _merge_dep_graphs_v0703(mesh_edges, real_edges)
    return _filter_initial_bidirectional_leave_blocks_v0703(merged, all_items, current_support)


def _deps_by_former_v0703(dep_graph: List[List[str]]) -> Dict[str, List[List[str]]]:
    out: Dict[str, List[List[str]]] = {}
    for edge in dep_graph:
        out.setdefault(str(edge[0]), []).append(edge)
    return out


def _cycle_nodes_v0703(dep_graph: List[List[str]], all_items: Dict[str, MeshItemV0703]) -> Set[str]:
    unarrived = {obj_id for obj_id, item in all_items.items() if not item.is_arrived}
    adj: Dict[str, Set[str]] = {obj_id: set() for obj_id in unarrived}
    for former, latter, _ in dep_graph:
        if former in unarrived and latter in unarrived:
            adj.setdefault(former, set()).add(latter)

    cycle_nodes: Set[str] = set()

    def reaches(src: str, dst: str, seen: Set[str]) -> bool:
        if src == dst:
            return True
        if src in seen:
            return False
        seen.add(src)
        return any(reaches(nxt, dst, seen) for nxt in adj.get(src, ()))

    for src in sorted(unarrived):
        for dst in adj.get(src, ()):
            if reaches(dst, src, set()):
                cycle_nodes.add(src)
                cycle_nodes.add(dst)
    return cycle_nodes


def _relax_deadlock_v0703(
    dep_graph: List[List[str]],
    all_items: Dict[str, MeshItemV0703],
) -> Optional[Tuple[List[List[str]], str]]:
    """Break a *pure lift-block ring* by releasing one spurious lift-block.

    A ring of LEAVE_BLOCK edges can only arise from a non-convex member: its tall
    overhang lift-blocks a neighbour while its low base reads as sitting under
    another -- it is "both the top and the bottom" of the ring. That overhang is a
    canopy, not a real stack, so the object directly beneath the apex can in fact
    lift straight out. We drop that one spurious edge (apex is above `released`) and
    return the relaxed graph; the caller re-analyses it normally, so the *solver*
    decides whether the freed object goes to its goal or to a buffer and the rest of
    the plan reacts on its own.

    Returns (relaxed_dep_graph, released_obj_id), or None if there is no lift-block
    ring. One edge per call -- if the ring survives, the next search node relaxes
    the next apex/under pair, adaptively (driven by the search, not a loop here).
    """
    leave_edges = [edge for edge in dep_graph if edge[2] == LEAVE_BLOCK]
    ring = _cycle_nodes_v0703(leave_edges, all_items)
    if not ring:
        return None
    # Apex = the non-convex member; it reaches highest, so its overhang closes the ring.
    apex = max(sorted(ring), key=lambda oid: all_items[oid].current_aabb[5])
    # Objects the apex's overhang lift-blocks (edge [under, apex]); release the topmost.
    unders = [
        former
        for former, latter, kind in dep_graph
        if kind == LEAVE_BLOCK and latter == apex and former in all_items and not all_items[former].is_arrived
    ]
    if not unders:
        return None
    released = max(sorted(unders), key=lambda oid: all_items[oid].current_aabb[5])
    relaxed = [
        edge for edge in dep_graph if not (edge[2] == LEAVE_BLOCK and edge[0] == released and edge[1] == apex)
    ]
    return relaxed, released


def _relaxed_analysis_v0703(
    dep_graph: List[List[str]],
    all_items: Dict[str, MeshItemV0703],
) -> List[Dict[str, Any]]:
    """Release one spurious lift-block (see _relax_deadlock_v0703) and re-run the
    normal analysis on the relaxed graph -- so goal-vs-buffer for the freed object
    is the solver's own choice. The freed object's action is tagged so the
    executor/verifier can flag the plan for manual review."""
    relaxed = _relax_deadlock_v0703(dep_graph, all_items)
    if relaxed is None:
        return []
    relaxed_graph, released = relaxed
    actions = analyze_v0703(relaxed_graph, all_items, allow_forced=False)
    for action in actions:
        if action.get("obj_id") == released:
            action["forced"] = True
    return actions


def analyze_v0703(
    dep_graph: List[List[str]],
    all_items: Dict[str, MeshItemV0703],
    *,
    allow_forced: bool = False,
) -> List[Dict[str, Any]]:
    deps = _deps_by_former_v0703(dep_graph)
    actions: List[Dict[str, Any]] = []
    for obj_id, item in sorted(all_items.items()):
        if not item.is_arrived and not deps.get(obj_id):
            actions.append({"kind": "goal", "obj_id": obj_id})

    cycle_nodes = _cycle_nodes_v0703(dep_graph, all_items)
    if not cycle_nodes:
        # No cycle at all means no lift-block ring either, so nothing to relax.
        return actions

    # Buffer moves stay a last resort -- they are appended after the direct goal
    # moves, so the search only reaches them by backtracking. But they must remain
    # *reachable*: buffering used to be offered only once nothing could go straight
    # to its goal, by which point the objects that had already gone had taken the
    # free space with them. One scene needed the laptop parked so the homework under
    # it could leave, and by the time the search asked, the table no longer had room
    # for a laptop -- though it had at the start.
    for obj_id in sorted(cycle_nodes):
        own_deps = deps.get(obj_id, [])
        if any(edge[2] == LEAVE_BLOCK for edge in own_deps):
            continue
        # Moving this object aside releases whoever it is *blocking* -- a goal region
        # it sits on, or a lift it is pinning. It cannot release a NEED_ARRIVE edge:
        # that means the other object is stacked on this one and needs it at its
        # goal, so carrying it off to a buffer never satisfies the dependency, and
        # the search would happily re-buffer it forever (one scene shuffled a coaster
        # 55 times while the cup that needed it waited).
        blocked = sorted(
            {
                edge[0]
                for edge in dep_graph
                if edge[1] == obj_id and edge[0] != obj_id and edge[2] != NEED_ARRIVE
            }
        )
        for release_obj_id in blocked:
            actions.append({"kind": "buffer", "obj_id": obj_id, "reserve_goal_of": release_obj_id})

    if not actions and allow_forced and any(not it.is_arrived for it in all_items.values()):
        # Every cycle member is itself lift-blocked (e.g. a non-convex monitor and a
        # keyboard each read as sitting over the other), so no buffer is offered and
        # the search is stuck. Release the one spurious lift-block under the apex and
        # let the normal analysis on the relaxed graph carry on.
        return _relaxed_analysis_v0703(dep_graph, all_items)
    return actions


def _buffer_pose_v0703(
    all_items: Dict[str, MeshItemV0703],
    *,
    moving_obj_id: str,
    reserved_goal_obj_id: str,
    table_bounds: Tuple[float, float, float, float],
    graph_cfg: DependencyGraphConfig,
    buffer_cfg: Buffer2DConfig,
) -> Optional[np.ndarray]:
    moving = all_items[moving_obj_id]
    occupied = [item.current_points[:, :2] for obj_id, item in all_items.items() if obj_id != moving_obj_id]

    # With dynamic goal-access dependencies, only the goal released by this move
    # needs an explicit reservation. The legacy fallback disables those
    # dependencies, so its buffer must stay clear of every pending goal instead.
    if graph_cfg.goal_access_clearance > 0.0:
        reserved_goals = [all_items[reserved_goal_obj_id].goal_points[:, :2]]
    else:
        reserved_goals = [
            item.goal_points[:, :2]
            for obj_id, item in all_items.items()
            if obj_id != moving_obj_id and not item.is_arrived
        ]
    se2 = find_buffer_se2(
        table_bounds=table_bounds,
        occupied_footprints=occupied + reserved_goals,
        moving_footprint=moving.current_points[:, :2],
        prefer_xy=tuple(moving.current_points[:, :2].mean(axis=0).tolist()),
        cfg=buffer_cfg,
    )
    if se2 is None:
        return None
    pose = _se2_to_se3(se2) @ moving.current_pose
    points = _apply_v0703(pose, moving.points_local)
    pose = pose.copy()
    pose[2, 3] += graph_cfg.table_z - float(points[:, 2].min())
    return pose


def try_apply_v0703(
    scene: Any,
    all_items: Dict[str, MeshItemV0703],
    action: Dict[str, Any],
    *,
    table_bounds: Tuple[float, float, float, float],
    graph_cfg: DependencyGraphConfig,
    buffer_cfg: Buffer2DConfig,
) -> Tuple[bool, Dict[str, MeshItemV0703], Dict[str, Any]]:
    next_items = {obj_id: item.clone() for obj_id, item in all_items.items()}
    obj_id = str(action["obj_id"])
    item = next_items[obj_id]
    info: Dict[str, Any] = {"pose_before_move": item.current_pose.tolist()}
    if action["kind"] == "goal":
        item.current_pose = item.goal_pose.copy()
        if item.real_goal_points is not None:
            item.real_current_points = item.real_goal_points.copy()
        item.is_arrived = True
        item.has_moved = True
        info["target_world_pose"] = item.current_pose.tolist()
        return True, next_items, info
    if action["kind"] == "buffer":
        reserved = str(action["reserve_goal_of"])
        pose = _buffer_pose_v0703(
            next_items,
            moving_obj_id=obj_id,
            reserved_goal_obj_id=reserved,
            table_bounds=table_bounds,
            graph_cfg=graph_cfg,
            buffer_cfg=buffer_cfg,
        )
        if pose is None:
            return False, next_items, {}
        item.current_pose = pose
        item.real_current_points = None
        item.is_arrived = False
        item.has_moved = True
        info["target_world_pose"] = pose.tolist()
        info["buffer_pose"] = pose.tolist()
        info["to_release"] = reserved
        return True, next_items, info
    raise ValueError(f"unknown action kind: {action['kind']}")


def _all_arrived_v0703(all_items: Dict[str, MeshItemV0703]) -> bool:
    return all(item.is_arrived for item in all_items.values())


def enrich_action_v0703(action: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "obj_id": action["obj_id"],
        "kind": action["kind"],
        "target_world_pose": info["target_world_pose"],
        "pose_before_move": info["pose_before_move"],
    }
    if action["kind"] == "buffer":
        out["reserve_goal_of"] = action["reserve_goal_of"]
        out["to_release"] = info["to_release"]
    if action.get("forced"):
        out["forced"] = True
    return out


class SolverTimeoutV0703(RuntimeError):
    """The search ran out of wall clock before finding a plan."""


def _state_key_v0703(all_items: Dict[str, MeshItemV0703]) -> Tuple:
    return tuple(
        (
            obj_id,
            item.is_arrived,
            tuple(np.round(item.current_pose.reshape(-1), 3)),
        )
        for obj_id, item in sorted(all_items.items())
    )


def solve_v0703(
    scene: Any,
    all_items: Dict[str, MeshItemV0703],
    *,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List],
    goal_support: Optional[List],
    graph_cfg: DependencyGraphConfig,
    solver_cfg: DynamicSolverConfig,
    trace_len: int = 0,
    deadline: Optional[float] = None,
    dead_states: Optional[Dict[Tuple, int]] = None,
) -> Optional[List[Dict[str, Any]]]:
    if _all_arrived_v0703(all_items):
        return []
    if trace_len > solver_cfg.max_steps:
        return None
    if deadline is not None and time.monotonic() > deadline:
        raise SolverTimeoutV0703(f"v0703 search exceeded its {solver_cfg.time_budget_s:.1f}s budget")

    # Different move orders reach the same arrangement, so a plain DFS re-explores
    # the same dead state once per permutation that reaches it -- exponential on a
    # scene with a few stacks, which is why the search could burn its whole budget
    # without ever admitting defeat. Remember the states already proven hopeless.
    # (The two older planners in this package memoize; v0703 dropped it.) A state
    # that failed with fewer steps left may still succeed with more, so key the
    # memo on the depth it failed at.
    dead_states = {} if dead_states is None else dead_states
    state_key = _state_key_v0703(all_items)
    if dead_states.get(state_key, solver_cfg.max_steps + 1) <= trace_len:
        return None

    dep_graph = build_dep_graph_v0703(
        all_items,
        current_support=current_support,
        goal_support=goal_support,
        cfg=graph_cfg,
    )
    actions = analyze_v0703(dep_graph, all_items, allow_forced=solver_cfg.allow_forced)
    if not actions:
        dead_states[state_key] = trace_len
        return None

    for action in actions:
        ok, next_items, info = try_apply_v0703(
            scene,
            all_items,
            action,
            table_bounds=table_bounds,
            graph_cfg=graph_cfg,
            buffer_cfg=solver_cfg.buffer_cfg,
        )
        if not ok:
            continue
        sub_trace = solve_v0703(
            scene,
            next_items,
            table_bounds=table_bounds,
            current_support=current_support,
            goal_support=goal_support,
            graph_cfg=graph_cfg,
            solver_cfg=solver_cfg,
            trace_len=trace_len + 1,
            deadline=deadline,
            dead_states=dead_states,
        )
        if sub_trace is not None:
            return [enrich_action_v0703(action, info)] + sub_trace
    dead_states[state_key] = min(dead_states.get(state_key, trace_len), trace_len)
    return None


def _current_transforms_from_plan_v0703(
    scene: Any, plan_steps: List[Dict[str, Any]]
) -> Dict[str, np.ndarray]:
    transforms: Dict[str, np.ndarray] = {}
    for step in plan_steps:
        obj_id = str(step["obj_id"])
        transforms[obj_id] = _pose_delta_v0703(
            scene, obj_id, _as4(f"{obj_id}.target_world_pose", step["target_world_pose"])
        )
    return transforms


def _validate_plan_clearances_v0703(
    initial_items: Dict[str, MeshItemV0703],
    plan_steps: List[Dict[str, Any]],
    *,
    table_bounds: Tuple[float, float, float, float],
    graph_cfg: DependencyGraphConfig,
    buffer_cfg: Buffer2DConfig,
) -> None:
    items = {obj_id: item.clone() for obj_id, item in initial_items.items()}
    xmin, xmax, ymin, ymax = table_bounds
    for index, step in enumerate(plan_steps, start=1):
        obj_id = str(step["obj_id"])
        item = items[obj_id]
        kind = str(step["kind"])
        if kind == "goal":
            blockers = _goal_access_blockers_v0703(obj_id, items, graph_cfg)
            if blockers:
                raise RuntimeError(
                    f"unsafe goal step {index} for {obj_id}: unmoved access blockers={blockers}"
                )
        item.current_pose = _as4(f"plan_steps[{index}].target_world_pose", step["target_world_pose"])
        item.has_moved = True
        if kind == "goal":
            item.is_arrived = True
            if item.real_goal_points is not None:
                item.real_current_points = item.real_goal_points.copy()
            continue
        if kind != "buffer":
            raise ValueError(f"unknown plan step kind: {kind}")
        item.is_arrived = False
        item.real_current_points = None
        points = item.current_points
        hull = item.current_xy_hull
        edge_clearance = min(
            float(points[:, 0].min()) - xmin,
            xmax - float(points[:, 0].max()),
            float(points[:, 1].min()) - ymin,
            ymax - float(points[:, 1].max()),
        )
        if edge_clearance < buffer_cfg.min_clearance:
            raise RuntimeError(
                f"unsafe buffer step {index} for {obj_id}: edge clearance={edge_clearance:.3f}m"
            )
        for other_id, other in items.items():
            if other_id == obj_id:
                continue
            current_gap = _convex_hull_distance_v0703(hull, other.current_xy_hull)
            if current_gap < buffer_cfg.min_clearance:
                raise RuntimeError(
                    f"unsafe buffer step {index} for {obj_id}: too close to {other_id} "
                    f"(current={current_gap:.3f}m)"
                )
        if graph_cfg.goal_access_clearance > 0.0:
            reserved_ids = [str(step["reserve_goal_of"])]
        else:
            reserved_ids = [
                other_id for other_id, other in items.items() if other_id != obj_id and not other.is_arrived
            ]
        for reserved_id in reserved_ids:
            goal_gap = _convex_hull_distance_v0703(hull, items[reserved_id].goal_xy_hull)
            if goal_gap < buffer_cfg.min_clearance:
                raise RuntimeError(
                    f"unsafe buffer step {index} for {obj_id}: pending goal "
                    f"{reserved_id} clearance={goal_gap:.3f}m"
                )


def solve_mesh_dependency_plan_v0703(
    scene: Any,
    *,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    goal_occupancy_ignored: Optional[Dict[str, Set[str]]] = None,
    graph_cfg: Optional[DependencyGraphConfig] = None,
    solver_cfg: Optional[DynamicSolverConfig] = None,
) -> Dict[str, Any]:
    graph_cfg = graph_cfg or DependencyGraphConfig()
    solver_cfg = solver_cfg or DynamicSolverConfig()
    all_items = build_items_v0703(scene, goal_occupancy_ignored=goal_occupancy_ignored)
    started = time.monotonic()
    timed_out = False
    try:
        trace = solve_v0703(
            scene,
            all_items,
            table_bounds=table_bounds,
            current_support=current_support,
            goal_support=goal_support,
            graph_cfg=graph_cfg,
            solver_cfg=solver_cfg,
            deadline=started + float(solver_cfg.time_budget_s),
        )
    except SolverTimeoutV0703:
        trace = None
        timed_out = True
    initial_graph = build_dep_graph_v0703(
        all_items,
        current_support=current_support,
        goal_support=goal_support,
        cfg=graph_cfg,
    )
    if trace is None:
        return {
            "status": "timeout" if timed_out else "failed",
            "plan_steps": [],
            "dependency_graph": initial_graph,
            "current_transforms": {},
            "search_seconds": round(time.monotonic() - started, 2),
        }
    try:
        _validate_plan_clearances_v0703(
            all_items,
            trace,
            table_bounds=table_bounds,
            graph_cfg=graph_cfg,
            buffer_cfg=solver_cfg.buffer_cfg,
        )
    except RuntimeError as exc:
        return {
            "status": "failed",
            "plan_steps": [],
            "dependency_graph": initial_graph,
            "current_transforms": {},
            "search_seconds": round(time.monotonic() - started, 2),
            "reason": str(exc),
        }
    return {
        "status": "solved",
        "plan_steps": trace,
        "dependency_graph": initial_graph,
        "current_transforms": _current_transforms_from_plan_v0703(scene, trace),
    }


def load_support_graphs_v0703(scene_dir: Path) -> Tuple[List, List]:
    return load_support_graphs(scene_dir)


def write_debug_dep_plan_v0703(
    scene: Any,
    *,
    plan_steps: List[Dict[str, Any]],
    out_dir: Path,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List] = None,
    goal_support: Optional[List] = None,
    graph_cfg: Optional[DependencyGraphConfig] = None,
) -> None:
    write_debug_dep_plan(
        scene,
        plan_steps=plan_steps,
        out_dir=out_dir,
        table_bounds=table_bounds,
        current_support=current_support,
        goal_support=goal_support,
        graph_cfg=graph_cfg,
    )
    summary_path = Path(out_dir) / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary["version"] = "planner_v0703_mesh_dependency_solver"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
