"""Grouped stack teleport planner (v0703, two-level).

Motivation
----------
When a set of objects ``{A, B, C, ...}`` sits on top of a base ``X`` in the
*current* scene AND the same objects sit on ``X`` in the *goal* scene (e.g. a
plate of sushi, a basket of bread), the flat v0703 planner has to disassemble
the whole stack -- lift every child off to a buffer, move the bare base to its
goal, then place each child back. That is many moves and heavy buffer pressure
on a crowded table, and it is not how a person moves a plate of food.

This planner treats such a stack as a *sub-problem*, exactly as the user framed
it: first solve the scene with ``{X + children}`` collapsed into ONE rigid
composite (the "outer" problem), so the whole stack travels to ``X``'s goal in a
single group move carrying the children at their *current* relative poses; then,
with ``X`` standing at its goal, solve the "inner" problem of shuffling the
children into their own goal poses on top of ``X`` (buffering across the whole
table when they block each other).

Scope (first version)
----------------------
* Two-level stacks only: a composite is a base ``X`` (itself resting on the
  table, i.e. NOT a preserved child of anything) plus the *leaf* children that
  are on ``X`` in both the current and goal support graphs. Three-level stacks
  fall back to flat planning.
* "Carry the intersection": only children on ``X`` in *both* scenes ride along.
  A child that leaves ``X`` (or joins it only in the goal) is planned normally.

Both levels reuse ``solve_v0703`` unchanged; this module only reshapes the item
set and the support graphs, then stitches the traces back together.

Output ``plan_steps`` (same list the executor consumes) gains one new kind:

* ``{"kind": "group", "sub_kind": "goal"|"buffer", "obj_id": <base>,
     "members": [...], "group_delta": 4x4, ...}`` -- rigidly move the base and
  every listed member by ``group_delta`` (planner table frame) at once.

Everything else stays a normal single-object ``goal`` / ``buffer`` step.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from organize_it.modules.dependency_teleport_planner_v2 import (
    DependencyGraphConfig,
    DynamicSolverConfig,
    _as4,
    _norm_pairs,
)
from organize_it.modules.mesh_dependency_solver_v0703 import (
    MeshItemV0703,
    _apply_v0703,
    _validate_plan_clearances_v0703,
    build_dep_graph_v0703,
    build_items_v0703,
    solve_mesh_dependency_plan_v0703,
    solve_v0703,
    SolverTimeoutV0703,
)


# ===========================================================================
# composite detection
# ===========================================================================
def detect_two_level_composites(
    current_support: Optional[List],
    goal_support: Optional[List],
    items: Dict[str, MeshItemV0703],
) -> Dict[str, List[str]]:
    """Return ``{base_id: [member_id, ...]}`` for every two-level preserved stack.

    A member is a child on ``base`` in BOTH the current and goal support graphs
    (the intersection). A base is eligible only if it is itself on the table --
    never a preserved child of another object -- and members must be leaves (not
    themselves a base of a preserved stack). Both restrictions keep this to the
    flat two-level case; deeper stacks are left to the flat planner.
    """
    cur = {(u, l) for u, l in _norm_pairs(current_support)}
    goal = {(u, l) for u, l in _norm_pairs(goal_support)}
    preserved = cur & goal
    preserved_uppers = {u for u, _ in preserved}

    by_base: Dict[str, Set[str]] = {}
    for upper, lower in preserved:
        if upper in items and lower in items:
            by_base.setdefault(lower, set()).add(upper)

    composites: Dict[str, List[str]] = {}
    for base, members in by_base.items():
        if base in preserved_uppers:
            continue  # base is itself stacked on a preserved parent -> 3-level, skip
        leaf_members = sorted(m for m in members if m not in by_base)
        if leaf_members:
            composites[base] = leaf_members
    return composites


# ===========================================================================
# outer problem: collapse each composite into one rigid item
# ===========================================================================
def _build_outer_items(
    base_items: Dict[str, MeshItemV0703],
    composites: Dict[str, List[str]],
) -> Tuple[Dict[str, MeshItemV0703], Dict[str, np.ndarray]]:
    """Merge each composite's members into its base item and return the reduced
    item set plus ``{base: group_delta}`` (the rigid current->goal delta)."""
    items: Dict[str, MeshItemV0703] = {oid: it for oid, it in base_items.items()}
    deltas: Dict[str, np.ndarray] = {}
    for base, members in composites.items():
        b = base_items[base].clone()
        x_cur = b.current_pose
        x_inv = np.linalg.inv(x_cur)

        local_parts = [b.points_local]
        real_parts: List[np.ndarray] = []
        if b.real_current_points is not None:
            real_parts.append(b.real_current_points)
        ignored: Set[str] = set(b.goal_occupancy_ignored)

        for m in members:
            mi = base_items[m]
            # member world points at their current pose, expressed in X's local frame
            local_parts.append(_apply_v0703(x_inv, mi.current_points))
            if mi.real_current_points is not None:
                real_parts.append(mi.real_current_points)
            ignored |= set(mi.goal_occupancy_ignored)
            del items[m]

        delta = b.goal_pose @ x_inv
        deltas[base] = delta
        b.points_local = np.concatenate(local_parts, axis=0)
        b.real_current_points = np.concatenate(real_parts, axis=0) if real_parts else None
        b.real_goal_points = (
            _apply_v0703(delta, b.real_current_points) if b.real_current_points is not None else None
        )
        b.goal_occupancy_ignored = ignored - set(members) - {base}
        b._derived = {}  # geometry changed -> drop cached point/aabb arrays
        items[base] = b
    return items, deltas


def _reduce_support(support: Optional[List], member_to_base: Dict[str, str]) -> List[List[str]]:
    """Rewrite a support graph for the outer problem: map every member id to its
    base, drop the resulting self-edges (now internal to a composite), dedup."""
    out: List[List[str]] = []
    seen: Set[Tuple[str, str]] = set()
    for upper, lower in _norm_pairs(support):
        u = member_to_base.get(upper, upper)
        l = member_to_base.get(lower, lower)
        if u == l or (u, l) in seen:
            continue
        seen.add((u, l))
        out.append([u, l])
    return out


def _group_step(
    base: str,
    members: List[str],
    outer_step: Dict[str, Any],
) -> Dict[str, Any]:
    """Turn a composite's outer goal/buffer step into a rigid group-move step.

    The group delta is taken straight from the composite's own move
    (``target @ inv(pose_before)``) so it is correct for both the goal placement
    and any buffer detour the composite takes on the way."""
    target = _as4("group.target", outer_step["target_world_pose"])
    before = _as4("group.pose_before", outer_step["pose_before_move"])
    delta = target @ np.linalg.inv(before)
    step: Dict[str, Any] = {
        "kind": "group",
        "sub_kind": outer_step["kind"],  # "goal" | "buffer"
        "obj_id": base,
        "members": list(members),
        "group_delta": delta.tolist(),
        "target_world_pose": outer_step["target_world_pose"],
        "pose_before_move": outer_step["pose_before_move"],
    }
    if outer_step["kind"] == "buffer":
        step["reserve_goal_of"] = outer_step.get("reserve_goal_of")
        step["to_release"] = outer_step.get("to_release")
    return step


# ===========================================================================
# inner problem: rearrange one composite's members on top of the placed base
# ===========================================================================
def _build_inner_items(
    base: str,
    members: List[str],
    base_items: Dict[str, MeshItemV0703],
    delta: np.ndarray,
) -> Dict[str, MeshItemV0703]:
    """Item set for the inner solve: the base standing arrived at its goal, the
    members carried onto it (current = delta @ current, goal = own goal), and
    every other scene object frozen as an arrived obstacle at its own goal so the
    global-table buffer search steers clear of the finished arrangement."""
    member_set = set(members)
    items: Dict[str, MeshItemV0703] = {}

    x = base_items[base].clone()
    x.current_pose = x.goal_pose.copy()
    if x.real_goal_points is not None:
        x.real_current_points = x.real_goal_points
    x.is_arrived = True
    x.has_moved = True
    x._derived = {}
    items[base] = x

    for m in members:
        mi = base_items[m].clone()
        mi.current_pose = delta @ mi.current_pose
        if mi.real_current_points is not None:
            mi.real_current_points = _apply_v0703(delta, mi.real_current_points)
        mi.is_arrived = False
        mi.has_moved = False
        mi._derived = {}
        items[m] = mi

    for oid, it in base_items.items():
        if oid == base or oid in member_set:
            continue
        o = it.clone()
        o.current_pose = o.goal_pose.copy()
        if o.real_goal_points is not None:
            o.real_current_points = o.real_goal_points
        o.is_arrived = True
        o.has_moved = True
        o._derived = {}
        items[oid] = o
    return items


def _solve_inner(
    scene: Any,
    base: str,
    members: List[str],
    base_items: Dict[str, MeshItemV0703],
    delta: np.ndarray,
    *,
    current_support: Optional[List],
    goal_support: Optional[List],
    table_bounds: Tuple[float, float, float, float],
    graph_cfg: DependencyGraphConfig,
    solver_cfg: DynamicSolverConfig,
    deadline: Optional[float],
) -> Optional[List[Dict[str, Any]]]:
    items = _build_inner_items(base, members, base_items, delta)
    # Pass the FULL scene support graphs, not just the members' own edges. Arrived
    # objects are skipped as dependency formers regardless, but their goal-support
    # edges must be present so the stack-mate exemptions fire: a non-member sibling
    # that also lands on the base (a child added to it only in the goal) is frozen
    # here as an arrived obstacle, and without its (sibling, base) edge it would
    # wrongly, permanently block a member's own goal on that base.
    trace = solve_v0703(
        scene,
        items,
        table_bounds=table_bounds,
        current_support=current_support,
        goal_support=goal_support,
        graph_cfg=graph_cfg,
        solver_cfg=solver_cfg,
        deadline=deadline,
    )
    if trace is not None:
        _validate_plan_clearances_v0703(
            items,
            trace,
            table_bounds=table_bounds,
            graph_cfg=graph_cfg,
            buffer_cfg=solver_cfg.buffer_cfg,
        )
    return trace


# ===========================================================================
# top-level entry
# ===========================================================================
def _flat_fallback(
    scene: Any,
    *,
    table_bounds: Tuple[float, float, float, float],
    current_support: Optional[List],
    goal_support: Optional[List],
    goal_occupancy_ignored: Optional[Dict[str, Set[str]]],
    graph_cfg: DependencyGraphConfig,
    solver_cfg: DynamicSolverConfig,
    fell_back_from: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result = solve_mesh_dependency_plan_v0703(
        scene,
        table_bounds=table_bounds,
        current_support=current_support,
        goal_support=goal_support,
        goal_occupancy_ignored=goal_occupancy_ignored,
        graph_cfg=graph_cfg,
        solver_cfg=solver_cfg,
    )
    if fell_back_from is not None:
        result["grouped_fallback"] = fell_back_from
    return result


def solve_grouped_mesh_dependency_plan_v0703(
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

    base_items = build_items_v0703(scene, goal_occupancy_ignored=goal_occupancy_ignored)
    composites = detect_two_level_composites(current_support, goal_support, base_items)

    # Grouping is a best-effort optimization: rigidly carrying a stack sometimes
    # makes an otherwise-solvable scene infeasible (a plate+food composite needs
    # more clear table to park than the pieces would individually). Whenever the
    # grouped search fails at any stage we fall back to the flat planner, so the
    # feature can only ever reduce moves, never lose a plan.
    def _fallback(fell_back_from: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return _flat_fallback(
            scene,
            table_bounds=table_bounds,
            current_support=current_support,
            goal_support=goal_support,
            goal_occupancy_ignored=goal_occupancy_ignored,
            graph_cfg=graph_cfg,
            solver_cfg=solver_cfg,
            fell_back_from=fell_back_from,
        )

    if not composites:
        return _fallback(None)

    member_to_base = {m: base for base, ms in composites.items() for m in ms}
    outer_items, deltas = _build_outer_items(base_items, composites)
    outer_cur = _reduce_support(current_support, member_to_base)
    outer_goal = _reduce_support(goal_support, member_to_base)

    started = time.monotonic()
    deadline = started + float(solver_cfg.time_budget_s)
    timed_out = False

    try:
        outer_trace = solve_v0703(
            scene,
            outer_items,
            table_bounds=table_bounds,
            current_support=outer_cur,
            goal_support=outer_goal,
            graph_cfg=graph_cfg,
            solver_cfg=solver_cfg,
            deadline=deadline,
        )
    except SolverTimeoutV0703:
        outer_trace = None
        timed_out = True

    initial_graph = build_dep_graph_v0703(
        outer_items,
        current_support=outer_cur,
        goal_support=outer_goal,
        cfg=graph_cfg,
    )

    if outer_trace is None:
        return _fallback(
            {
                "status": "timeout" if timed_out else "failed",
                "stage": "outer",
                "composites": {b: list(m) for b, m in composites.items()},
                "search_seconds": round(time.monotonic() - started, 2),
            }
        )

    _validate_plan_clearances_v0703(
        outer_items,
        outer_trace,
        table_bounds=table_bounds,
        graph_cfg=graph_cfg,
        buffer_cfg=solver_cfg.buffer_cfg,
    )

    # Expand the outer trace: composite steps become group moves, the rest pass
    # through unchanged.
    steps: List[Dict[str, Any]] = []
    outer_composite_order: List[str] = []
    for st in outer_trace:
        oid = str(st["obj_id"])
        if oid in composites:
            steps.append(_group_step(oid, composites[oid], st))
            if st["kind"] == "goal":
                outer_composite_order.append(oid)
        else:
            steps.append(st)

    # Inner rearrangement runs after the whole outer plan (every non-member is at
    # its goal by then), in the order the composites reached their goals.
    for base in outer_composite_order:
        inner_deadline = time.monotonic() + float(solver_cfg.time_budget_s)
        try:
            inner_trace = _solve_inner(
                scene,
                base,
                composites[base],
                base_items,
                deltas[base],
                current_support=current_support,
                goal_support=goal_support,
                table_bounds=table_bounds,
                graph_cfg=graph_cfg,
                solver_cfg=solver_cfg,
                deadline=inner_deadline,
            )
        except SolverTimeoutV0703:
            inner_trace = None
        if inner_trace is None:
            return _fallback(
                {
                    "status": "failed",
                    "stage": "inner",
                    "failed_base": base,
                    "composites": {b: list(m) for b, m in composites.items()},
                    "search_seconds": round(time.monotonic() - started, 2),
                }
            )
        for st in inner_trace:
            st = dict(st)
            st["inner_of"] = base  # provenance: this step rearranges base's stack
            steps.append(st)

    return {
        "status": "solved",
        "plan_steps": steps,
        "dependency_graph": initial_graph,
        "composites": {b: list(m) for b, m in composites.items()},
        "search_seconds": round(time.monotonic() - started, 2),
    }
