"""Spring-model layout optimization for streamline v2 (experimental Step I / Step J).

This is an alternative to ``unified_layout_optimization``. That module repairs a
layout by *projection*: it computes per-pair minimum translation vectors and
applies them, damped, until nothing overlaps. It has no objective function, so it
cannot say how good a layout is, only whether it is legal -- and, worse, it has no
restoring force for most of the DSL's intent. ``evenly_spaced_from_anchor`` and the
offset relations are realized by DOF filling and then destroyed for free, because
nothing in the loop knows they exist.

Here the layout is a **mass-spring system with a real energy**, and the layout is
the energy minimizer:

    E(delta) = E_spring(delta) + w * [ E_collide(delta) + E_bound(delta) ]

``delta`` is a per-DOF displacement from the DSL's own solution. Three facts make
this clean:

1. **The rest lengths vanish.** The initial layout is ``compute_layout_poses``'s
   exact solution of the filled DSL, so every offset relation is satisfied to
   machine precision at ``delta = 0``. A spring on "phone.x = plate.x + 0.197"
   therefore contributes ``0.5*k*(dx_phone - dx_plate)^2`` -- the 0.197 cancels.
   The DSL never appears as a number in the energy, only as a topology.

2. **The DSL is a forest, one per axis.** Each object's x is written by exactly one
   constraint (``table_xy`` roots it, ``*_offset_from`` chains it, ``in_same_line``
   shares it) and likewise for y. So the spring graph is unambiguous and needs no
   conflict resolution -- that is what makes this model fit the DSL rather than
   being bolted onto it.

3. **Rigid relations are variable elimination, not penalties.** ``on_top_of`` /
   ``in_holder`` share both axes; ``in_same_vertical_line`` shares x only,
   ``in_same_horizontal_line`` y only. Members of a class are one variable, so
   forces on them sum by construction and no stiffness has to fight to hold a stack
   or a row together. A row cannot be "broken" by a strong enough push, because
   there is no DOF in which to break it.

Objects enter the collision term as **unions of grid squares**, not point clouds:
the union contains the object, so the test can only be too cautious, and the
cells' quantization is the same padding the layout needs anyway (see the geometry
section). That choice is what keeps this file short -- squares on a shared grid
have an exact closed-form distance, so there are no KD-trees, no cloud thinning,
no neighbour lists and no two-phase search-then-verify.

Physics beats intent by **penalty continuation**: springs keep a fixed stiffness
while ``w`` escalates until collision and table-boundary violations are gone. The
constraint hierarchy is thus numerical, not ad hoc -- and when the escalation
cannot clear a violation, that is a real statement about the scene, not a solver
mood.

What this buys beyond legality: **the spring strains are the per-constraint
residual report**. ``E_spring``'s decomposition says exactly which DSL relation was
stretched and by how much -- i.e. how much tax physics charged each piece of the
VLM's intent. ``unified_layout_optimization`` can only report a total displacement
per object, which cannot distinguish "the whole row shifted 5cm, intent intact"
from "the row was torn apart".

Nothing here imports into the live pipeline; ``unified_layout_optimization``
remains what Step I / Step J call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

# Minimum clearance between two objects. Well above the 7.07mm diagonal of the
# planner's 5mm cell -- below that, two objects can sit 3mm apart and still share a
# cell, so a layout that merely un-overlaps balances on a rounding difference. It
# is set far above even that because the geometry it is measured on under-states
# the objects: see the CELL_M note. 12mm was the projection solver's value; at
# 12mm, oi_0052 planned a milk carton inside a cereal box, the executor lifted it
# 11cm to clear, and it toppled on release. 20mm places it upright.

# Grid resolution for the square proxy. See the geometry section below: an object
# is the union of the cells it occupies, which contains it, so the proxy can only
# be too cautious. 5mm matches the planner's own quantization, costs ~4% false
# alarms on real pairs, and its quantization error is not waste -- it is the pad
# the layout needs anyway, spent once.
CELL_M = 0.005

# Spring stiffnesses (relative; only ratios matter, the penalty weight carries the
# absolute scale).
K_OFFSET = 1.0  # a *_offset_from relation: "keep this gap"
K_ANCHOR = 4.0  # a table_xy relation: pinned to the table, so stiffer than a relative gap
K_EVEN = 1.0  # one link of an evenly_spaced chain
# A row demoted from hard to soft (see the relaxation ladder in
# optimize_layout_springs). Stiff enough that the row bends only under a force it
# genuinely cannot escape, soft enough that it bends instead of deadlocking.
K_LINE = 20.0
# Every DOF is weakly tied to its DSL intent. Without this an object that no
# relation mentions has no restoring force at all: once a collision pushes it, it
# stays pushed. This is what `polish_towards_intent` tries to recover after the
# fact in the projection solver, done properly instead -- as a term in the energy.
K_DRIFT = 0.05

# Penalty continuation. w0 is deliberately the same order as the stiffnesses, NOT
# already-dominant: this is a homotopy, and the whole point is to track the
# solution as physics is turned up. Starting at a crushing weight instead makes
# the first solve a pure collision-resolution problem in which the springs are
# noise, and L-BFGS settles into whatever feasible basin it reaches first --
# feasible, but with the intent shredded on the way. Growing from parity keeps the
# minimizer near the DSL's configuration and only pushes it as far as it must go.

# ...and the escalation STOPS here, on purpose. A penalty method balances spring
# against penalty, so it settles at a residual penetration of about
# k*strain/w -- it approaches feasibility, never reaches it. The textbook answer
# is w -> infinity, but the Hessian scales with w, and past ~1e5 L-BFGS's line
# search fails outright on this objective (it returns ABNORMAL having moved
# nothing), so cranking w further does not converge harder, it stops converging at
# all. The residual does not need to be zero, though -- it needs to be invisible to
# the referee, and SOLVE_MARGIN_M is the room set aside for exactly that. Cap w
# where the residual is comfortably inside the margin and let the margin do the
# rest. w_max * SOLVE_MARGIN_M must exceed the largest spring force in play.


# NOTE there is deliberately no violation tolerance anywhere in this module. The
# obvious way to cope with a penalty method's residual is to forgive violations
# below some epsilon -- and that is exactly how a solver comes to certify a layout
# the referee then rejects, since the referee forgives nothing. The residual is
# real; it is handled by leaving room for it (SOLVE_MARGIN_M) rather than by
# grading it away. Every check here asks the referee's question: any contact at
# all, at the true threshold, is a violation.

# The solver separates to a wider margin than the one it is judged on. A penalty
# method converges to a residual penetration of about F/w, never to exactly zero,
# so a solver aiming *at* the referee's threshold always lands just inside it. Aim
# past the line by more than F/w and the residual falls in the slack instead.
# (Same argument as SAFETY_GAP_M over the 5mm cell diagonal, one level down: clear
# the test you will actually be given by more than your own noise.)
#
# This and PENALTY_W_MAX are one decision, not two: together they must satisfy
# SOLVE_MARGIN_M > F_max/PENALTY_W_MAX, where F_max is the largest spring force a
# scene develops. At 2mm/2e4 one scene in the representative 100 settled 13um shy
# of the referee's line -- feasible on any physical reading, since 12mm is itself
# padding over a 7.07mm quantization, but the referee forgives nothing and it was
# correctly reported as degraded. 3mm/5e4 gives that scene ~7x the room it needed.
# Raising the margin costs a little intent (contacting pairs separate slightly
# further than required); raising w past ~1e5 costs convergence itself.

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Field:
    """One geometry field (mesh or real partial cloud) to keep valid.

    Mirrors ``unified_layout_optimization.Field`` so both solvers can be fed from
    the same ``_unified_fields`` helper and compared on identical geometry.
    """

    name: str
    points: dict[str, np.ndarray]
    collide_ids: list[str]
    contain_ids: list[str]
    support_map: dict[str, str]
    exempt_pairs: set[frozenset]
    # Accepted and ignored: kept so a caller can hand the same Field to either
    # solver. A separate 3D mesh-proximity test is redundant here -- SAFETY_GAP_M
    # (20mm) exceeds the 10mm clearance that test enforced, and XY distance bounds
    # 3D distance from below, so clearing the XY gap clears it automatically.
    check_3d: bool = False


@dataclass
class Spring:
    """One DSL relation, as an energy term over DOF displacements."""

    kind: str  # dsl constraint type, for the strain report
    axis: str  # 'x' | 'y'
    var: int  # DOF index of the object side
    anchor_var: int | None  # DOF index of the anchor side; None => tied to the table
    k: float
    objects: tuple[str, ...]

    @property
    def rigid(self) -> bool:
        """Both ends share a DOF, so this relation cannot be violated at all."""
        return self.anchor_var is not None and self.anchor_var == self.var


# ---------------------------------------------------------------------------
# DOF structure: the per-axis forest the DSL already is
# ---------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a: str, b: str) -> None:
        if a not in self.parent or b not in self.parent:
            return
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


# The relations that make two objects one body. on_top_of / in_holder bind both
# axes; a shared line binds only the axis it names.
_RIGID_BOTH = {"on_top_of": "anchor", "in_holder": "holder"}
_SHARED_LINE_AXIS = {"in_same_vertical_line": "x", "in_same_horizontal_line": "y"}

# Every DSL constraint type this model knows how to answer for, and how it enters:
#   anchor  -- pins a DOF to the table (a spring to ground)
#   spring  -- a metric gap between two DOFs
#   rigid   -- fuses DOFs, handled in build_dof_map
#   ignore  -- carries no XY content (align_axis is a yaw)
_CONSTRAINT_ROLE = {
    "table_xy": "anchor",
    "table_x": "anchor",
    "table_y": "anchor",
    "x_offset_from": "spring",
    "y_offset_from": "spring",
    "xy_offset_from": "spring",
    "evenly_spaced_from_anchor": "spring",
    "on_top_of": "rigid",
    "in_holder": "rigid",
    "in_same_vertical_line": "rigid",
    "in_same_horizontal_line": "rigid",
    "align_axis": "ignore",
}


class UnknownConstraint(ValueError):
    """A DSL constraint this model has no term for.

    Raised rather than skipped, on purpose. Silently ignoring a constraint is
    exactly how the projection solver came to shred ``evenly_spaced_from_anchor``:
    the relation was filled, never given a restoring force, destroyed for free, and
    then dropped at bake time -- with nothing anywhere reporting that an intent had
    been discarded. A layout model must answer for every constraint it is handed,
    or say out loud that it cannot.
    """


def assert_known_constraints(constraints: list[dict]) -> None:
    unknown = sorted(
        {
            str(relation.get("type"))
            for relation in constraints
            if isinstance(relation, dict) and str(relation.get("type")) not in _CONSTRAINT_ROLE
        }
    )
    if unknown:
        raise UnknownConstraint(f"no spring model for DSL constraint type(s): {unknown}")


@dataclass
class DofMap:
    """Object -> DOF index, per axis. A DOF is a set of objects locked together."""

    x_of: dict[str, int]
    y_of: dict[str, int]
    n_x: int
    n_y: int
    x_members: list[list[str]]
    y_members: list[list[str]]

    def var(self, object_id: str, axis: str) -> int:
        return self.x_of[object_id] if axis == "x" else self.n_x + self.y_of[object_id]

    @property
    def n_vars(self) -> int:
        return self.n_x + self.n_y


def build_dof_map(object_ids: list[str], constraints: list[dict], *, hard_lines: bool = True) -> DofMap:
    """Collapse rigid relations into shared DOFs, one forest per axis.

    ``hard_lines=False`` leaves ``in_same_*_line`` out of the fusion, so a row
    becomes a set of independent DOFs held together by stiff springs instead. See
    the relaxation ladder in :func:`optimize_layout_springs` for when that happens.
    A stack (``on_top_of`` / ``in_holder``) is never demoted: bending a row is a
    compromise, floating a book off the plate it rests on is nonsense.
    """
    ux = _UnionFind(object_ids)
    uy = _UnionFind(object_ids)
    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = str(relation.get("type"))
        anchor_key = _RIGID_BOTH.get(kind)
        if anchor_key is not None:
            obj, anchor = str(relation.get("object")), str(relation.get(anchor_key))
            ux.union(obj, anchor)
            uy.union(obj, anchor)
            continue
        axis = _SHARED_LINE_AXIS.get(kind) if hard_lines else None
        if axis is not None:
            members = [str(value) for value in relation.get("objects", [])]
            anchor = str(relation.get("anchor", members[0] if members else ""))
            for member in members:
                (ux if axis == "x" else uy).union(anchor, member)

    def _index(uf: _UnionFind) -> tuple[dict[str, int], int, list[list[str]]]:
        roots: dict[str, int] = {}
        of: dict[str, int] = {}
        members: list[list[str]] = []
        for object_id in object_ids:
            root = uf.find(object_id)
            if root not in roots:
                roots[root] = len(members)
                members.append([])
            of[object_id] = roots[root]
            members[roots[root]].append(object_id)
        return of, len(members), members

    x_of, n_x, x_members = _index(ux)
    y_of, n_y, y_members = _index(uy)
    return DofMap(x_of=x_of, y_of=y_of, n_x=n_x, n_y=n_y, x_members=x_members, y_members=y_members)


def build_springs(
    object_ids: list[str], constraints: list[dict], dof: DofMap, *, hard_lines: bool = True
) -> list[Spring]:
    """Every DSL relation that carries an offset becomes a spring.

    Relations with no metric content (``align_axis`` is a yaw, ``on_top_of`` is
    topology) contribute nothing here -- ``on_top_of`` already did its work by
    fusing DOFs in :func:`build_dof_map`.
    """
    known = set(object_ids)
    springs: list[Spring] = []

    def add(kind: str, axis: str, obj: str, anchor: str | None, k: float) -> None:
        if obj not in known or (anchor is not None and anchor not in known):
            return
        springs.append(
            Spring(
                kind=kind,
                axis=axis,
                var=dof.var(obj, axis),
                anchor_var=None if anchor is None else dof.var(anchor, axis),
                k=k,
                objects=(obj,) if anchor is None else (obj, anchor),
            )
        )

    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = str(relation.get("type"))
        if kind == "table_xy":
            obj = str(relation.get("object"))
            add(kind, "x", obj, None, K_ANCHOR)
            add(kind, "y", obj, None, K_ANCHOR)
        elif kind == "table_x":
            add(kind, "x", str(relation.get("object")), None, K_ANCHOR)
        elif kind == "table_y":
            add(kind, "y", str(relation.get("object")), None, K_ANCHOR)
        elif kind == "x_offset_from":
            add(kind, "x", str(relation.get("object")), str(relation.get("anchor")), K_OFFSET)
        elif kind == "y_offset_from":
            add(kind, "y", str(relation.get("object")), str(relation.get("anchor")), K_OFFSET)
        elif kind == "xy_offset_from":
            obj, anchor = str(relation.get("object")), str(relation.get("anchor"))
            add(kind, "x", obj, anchor, K_OFFSET)
            add(kind, "y", obj, anchor, K_OFFSET)
        elif kind == "evenly_spaced_from_anchor":
            axis = str(relation.get("axis", "x"))
            if axis not in ("x", "y"):
                continue
            # One spring per consecutive pair, all with the same stiffness. That is
            # what makes evenness survive: if the row has to compress, equal springs
            # in series compress equally, so the gaps stay equal to each other even
            # as they shrink. Springs between every pair would instead freeze the
            # row rigid and pit "keep the spacing" against "keep it even".
            #
            # Consecutive means consecutive ALONG THE AXIS, which is what the DSL's
            # own `order` records. Falling back to `objects` order would chain the
            # row in whatever sequence the VLM happened to list it, and springs
            # across a scrambled order do not model a row at all.
            order = [str(value) for value in relation.get("order", relation.get("objects", []))]
            members = [m for m in order if m in known]
            for a_id, b_id in zip(members, members[1:]):
                add(kind, axis, b_id, a_id, K_EVEN)
        elif kind in _SHARED_LINE_AXIS and not hard_lines:
            # The row was demoted: hold it with stiff springs to its anchor instead
            # of one shared DOF. It can now bend, and how far it bent is recorded as
            # strain rather than being silently unavailable.
            axis = _SHARED_LINE_AXIS[kind]
            members = [str(value) for value in relation.get("objects", []) if str(value) in known]
            anchor = str(relation.get("anchor", members[0] if members else ""))
            for member in members:
                if member != anchor:
                    add(kind, axis, member, anchor, K_LINE)

    # Every DOF is weakly pinned to where the DSL put it, so nothing drifts on a
    # whim and the minimizer prefers the solution closest to the intent.
    for var in range(dof.n_vars):
        springs.append(
            Spring(
                kind="dsl_intent",
                axis="x" if var < dof.n_x else "y",
                var=var,
                anchor_var=None,
                k=K_DRIFT,
                objects=(),
            )
        )
    return springs


# ---------------------------------------------------------------------------
# Geometry: objects as unions of grid squares
# ---------------------------------------------------------------------------
#
# An object is approximated by the CELLS of a fixed grid that its points occupy.
# The union of those squares strictly contains the object, so
#
#     proxy_distance(A, B) <= true_distance(A, B)
#
# and therefore "proxy is GAP apart" implies "the objects are GAP apart". The
# approximation can only ever be too cautious, never unsafe -- it costs
# completeness (a layout may be called infeasible when it was not), never
# soundness. Measured on 744 real pairs at 5mm cells: zero unsound verdicts, 4.3%
# false alarms.
#
# Why approximate at all, when the exact point clouds are right there: the
# precision of a point-exact test is not real. The layout is planned on a
# reconstructed mesh which is systematically SMALLER than the asset the executor
# actually places, so a sub-millimetre distance on this geometry is a precise
# answer to the wrong question -- which is why placements certified clear here
# still arrive penetrating, and why the gap has to be padded anyway. The cells'
# quantization error and that pad are the same quantity, so the coarse proxy
# spends it once instead of computing a false precision and then padding it.
#
# It is also most of why this file is short. Squares on a shared grid have an
# exact closed-form distance, so there are no KD-trees to build, no clouds to
# thin, no neighbour lists to maintain, and no two-phase search-then-verify.


def _cells(points_xy: np.ndarray, cell: float) -> np.ndarray:
    """Occupied cells, as centres, keeping only the boundary ones.

    An interior cell is enclosed on all four sides, so no point of it can ever be
    the closest point to a disjoint neighbour -- carrying it would change no
    distance and no gradient.
    """
    if len(points_xy) == 0:
        return points_xy.reshape(0, 2)
    keys = np.floor(points_xy / cell).astype(np.int64)
    occupied = set(map(tuple, keys))
    boundary = [
        key
        for key in occupied
        if not all((key[0] + dx, key[1] + dy) in occupied for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    ]
    grid = np.array(boundary or list(occupied), dtype=np.float64)
    return (grid + 0.5) * cell


# ---------------------------------------------------------------------------
# The energy and its gradient
# ---------------------------------------------------------------------------


def _displacements(theta: np.ndarray, dof: DofMap, object_ids: list[str]) -> dict[str, np.ndarray]:
    return {
        oid: np.array([theta[dof.x_of[oid]], theta[dof.n_x + dof.y_of[oid]]], dtype=np.float64)
        for oid in object_ids
    }


def _spring_energy_grad(theta: np.ndarray, springs: list[Spring]) -> tuple[float, np.ndarray]:
    energy = 0.0
    grad = np.zeros_like(theta)
    for spring in springs:
        if spring.rigid:
            continue  # both ends are the same variable: no DOF to stretch
        if spring.anchor_var is None:
            stretch = theta[spring.var]
            energy += 0.5 * spring.k * stretch * stretch
            grad[spring.var] += spring.k * stretch
        else:
            stretch = theta[spring.var] - theta[spring.anchor_var]
            energy += 0.5 * spring.k * stretch * stretch
            grad[spring.var] += spring.k * stretch
            grad[spring.anchor_var] -= spring.k * stretch
    return energy, grad


def _scatter(forces: dict[str, np.ndarray], dof: DofMap, grad: np.ndarray) -> None:
    """Sum each object's 2D force onto its DOFs.

    This is where a rigid body's members pool their forces: two objects sharing an
    x DOF add their x-forces into the same slot, which is exactly "the row moves
    under the sum of what acts on it".
    """
    for oid, force in forces.items():
        grad[dof.x_of[oid]] += force[0]
        grad[dof.n_x + dof.y_of[oid]] += force[1]


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
