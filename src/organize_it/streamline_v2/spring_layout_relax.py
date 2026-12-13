"""Explicit force-relaxation layout solver (parallel to spring_layout_optimization).

Same physics as ``spring_layout_optimization`` -- springs at the DSL's own rest
lengths, the square-cell collision proxy, table containment -- but solved by
**explicit overdamped stepping** instead of L-BFGS penalty continuation. Each step
computes the force on every object from the current positions, moves them all by a
clamped fraction of it, and lets the disturbance ripple outward one hop per step
(object B moving only changes the B-C spring's force at the *next* force
evaluation). It is watched relaxing to equilibrium rather than solved in one shot.

Why a second solver at all: explicit stepping does not need the force field to be
the gradient of an energy, so it can carry two forces L-BFGS's objective cannot
express cleanly --

  1. a **boundary force with a floor** (``F_MIN_BOUND``): an object past the table
     margin is pulled back with at least this magnitude however hard its neighbours
     resist, so it cannot be wedged permanently off the table by internal springs.
     It is not a hard projection -- the object is only ever dragged *to* the margin
     line, so a scene that genuinely does not fit settles into a bounded oscillation
     around that line instead of a clean lie.

  2. an **evenly_spaced group force** that pulls each gap toward the group's mean
     gap. The consecutive springs already make evenness *emergent*; this makes it
     *enforced*, and -- being a force, not an energy term -- it can be as stiff as
     the row needs without a matching potential.

The DOF and spring structure is reused verbatim from ``spring_layout_optimization``:
the per-axis DOF forest (``build_dof_map`` -- on_top/in_holder fuse both axes, a line
fuses only its own axis) and the offset/anchor/even-consecutive springs
(``build_springs``). The square-cell proxy (``_prepare_field``) is reused too, but
NOT its per-cell pair energy: collisions here use a shape-aware **swept clearance**
(see ``_swept_collision_forces``) -- one monotonic number per object pair, from the
facing edges over the rows they share -- because the per-cell min-penetration-axis
sum is non-monotonic under deep overlap and traps explicit stepping in a limit
cycle. Only the solver loop, this collision term, and the two forces above are new.

There is deliberately **no relaxation ladder** and no clean/degraded proof. A line
binds one axis and is rigid on it; its members stay springy on the other axis
(that is where evenly_spaced lives), so an over-full row compresses on the free axis
rather than deadlocking, and whatever bounded state 100 steps reach is taken as the
answer -- poses from the real result, and (for a row) the DSL re-derived at the mean
gap.

Nothing here imports into the live pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from organize_it.modules.dependency_teleport_planner_v2 import DependencyGraphConfig
from organize_it.streamline_v2.spring_layout_optimization import (
    CELL_M,
    Field,
    _RIGID_BOTH,
    _SHARED_LINE_AXIS,
    _cells,
    _displacements,
    _scatter,
    _spring_energy_grad,
    assert_known_constraints,
    build_dof_map,
    build_springs,
)

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------
#
# The spring stiffnesses live in spring_layout_optimization (K_OFFSET etc.) and
# reach here baked into the Spring objects build_springs returns. What is new here
# is the balance between those springs and the non-conservative forces, plus the
# integrator. These want an empirical tuning pass on the eval scenes; the values
# below are a sane starting point, not a settled answer.

# Collision force = K_COLLIDE * (gap_target - clearance), pushing apart along the
# separating axis (see _swept_collision_forces). Unlike the per-cell energy gradient
# the L-BFGS module minimizes, the swept clearance is MONOTONIC in separation -- push
# them apart and the deficit shrinks, always -- so explicit stepping cannot enter the
# limit cycle a non-monotonic force traps it in. K_COLLIDE dominates the springs
# (order 1-4) so contacts win; at rest the residual penetration is ~ F_spring /
# K_COLLIDE, and SAFETY_GAP_M pads it.
K_COLLIDE = 2.0e3

# Default clearance the layout is judged on. 20mm (not the L-BFGS module's 12mm):
# the gap is padding over the reconstruction-vs-asset size mismatch, and 20mm is
# what stands a milk carton upright where 12mm let it topple (see SAFETY_GAP_M's
# note). This module carries its own default rather than importing SAFETY_GAP_M so
# the two solvers can be swept independently.
GAP_M = 0.020

# Aim collisions PAST the judged gap by this much. A penalty-style balance settles
# at clearance = gap - F_spring / K_COLLIDE, i.e. a sub-mm deficit; aiming at
# gap + margin lands that deficit inside the margin so the true clearance still
# clears the real gap. Measured max residual was ~0.3mm, so 1mm is ~3x headroom.
# This pads the TARGET, never the verdict -- the final check uses the true gap.
COLLIDE_MARGIN_M = 0.001

# Boundary pull-back. K_BOUND is the per-metre stiffness of the soft wall; F_MIN is
# the floor described above -- the smallest inward force a strayed object feels, so
# internal resistance cannot cancel it to zero. Both are physical forces (already in
# the same units the step integrates), not gradients.
K_BOUND = 3.0e3
F_MIN_BOUND = 8.0

# The evenly_spaced mean-equalization stiffness. "Sizable" per the design: a gap
# that drifts off the group mean is pulled back hard, so the row equalizes faster
# than it drifts. It rides on TOP of the K_EVEN consecutive springs, not instead.
K_EVEN_MEAN = 8.0

# Overdamped integrator: no mass, no velocity. The move is force * STEP_COEF, capped
# per axis at MAX_STEP_M so a deep penetration (huge force) still steps sanely and
# the ripple stays one bounded hop per step rather than a teleport. N_STEPS is a
# ceiling, not a fixed cost: the loop stops early the step the layout is clean at the
# true gap. A deep initial overlap (e.g. two objects the DSL nested by ~90mm) needs
# ~150-200 steps to separate at MAX_STEP_M/step; an already-fine scene stops in a few
# dozen. The budget is sized for the former; the early stop spares the latter.
STEP_COEF = 5.0e-4
MAX_STEP_M = 0.002
N_STEPS = 500


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class RelaxSummary:
    status: str  # "relaxed" (no violation at the true threshold) | "residual"
    steps: int
    max_displacement_m: float
    max_violation_m: float
    max_force: float
    displacements: dict[str, list[float]] = field(default_factory=dict)
    violations: list[dict[str, object]] = field(default_factory=list)
    boundary_excess: list[dict[str, object]] = field(default_factory=list)
    even_gaps: list[dict[str, object]] = field(default_factory=list)
    # Optional theta snapshots (per-DOF displacement) for visualizing the ripple.
    trajectory: list[list[float]] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "version": 1,
            "method": "spring_layout_relax",
            "status": self.status,
            "steps": self.steps,
            "max_displacement_m": self.max_displacement_m,
            "max_violation_m": self.max_violation_m,
            "max_force": self.max_force,
            "displacements": self.displacements,
            "violations": self.violations,
            "boundary_excess": self.boundary_excess,
            "even_gaps": self.even_gaps,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Geometry: per-object edge profiles + a swept clearance read from them
# ---------------------------------------------------------------------------
#
# The clearance between A and B along X is: bin both by cell-ROW in Y and, in every
# row they share, take A's facing edge against B's -- the tightest row is the nearest
# approach. The only thing that test reads is, per row, each object's MIN and MAX
# along-axis cell; every interior cell is irrelevant. And that per-row min/max is a
# fixed property of the object's SHAPE -- translation just shifts it -- so it is
# computed ONCE per object (an "edge profile"), never per step or per pair.
#
# At pair time two profiles are compared by index. Their grids are the same lattice,
# offset by the pair's relative displacement, which is a fractional number of cells:
# a B-row straddles two A-rows. Both bracketing integer shifts are tried and the
# tighter facing distance kept (a row the shift lands on an empty cell reads +inf and
# drops out). Four such 1-D sweeps make a pair -- two shifts for X (binned by Y), two
# for Y (binned by X) -- each O(shared rows) of pure array arithmetic.


@dataclass
class _RelaxPrep:
    name: str
    lows: dict[str, np.ndarray]
    highs: dict[str, np.ndarray]
    contain_ids: list[str]
    pairs: list[tuple[str, str]]
    # Edge profiles, dense over each object's occupied rows/cols. ``yrow_*`` is the
    # min/max x-centre per y-row (for the X sweep); ``xcol_*`` the min/max y-centre
    # per x-col (for the Y sweep). Empty lines carry +inf / -inf.
    yrow0: dict[str, int]
    yrow_min: dict[str, np.ndarray]
    yrow_max: dict[str, np.ndarray]
    xcol0: dict[str, int]
    xcol_min: dict[str, np.ndarray]
    xcol_max: dict[str, np.ndarray]


def _edge_profile(cells: np.ndarray, along: int, binax: int, cell: float):
    """Dense min/max of ``along`` per integer bin of ``binax``. Returns (bin0, mn, mx)."""
    bins = np.floor(cells[:, binax] / cell).astype(np.int64)
    b0 = int(bins.min())
    length = int(bins.max()) - b0 + 1
    mn = np.full(length, np.inf)
    mx = np.full(length, -np.inf)
    idx = bins - b0
    np.minimum.at(mn, idx, cells[:, along])
    np.maximum.at(mx, idx, cells[:, along])
    return b0, mn, mx


def _prepare_relax(fld: Field, cfg: DependencyGraphConfig, cell: float) -> _RelaxPrep:
    """Lighter prepare for the relaxation solver: one edge profile per object.

    Unlike the L-BFGS module's ``_prepare_field``, this does NOT precompute per-pair
    z-filtered cell sets (the swept clearance never touches them -- that was ~90 of
    ~100 ``_cells`` calls per scene, the batch's dominant cost). It reduces each
    object's boundary cells to row/column edge profiles -- all the sweep reads -- and
    lists the pairs worth testing (dropping exempt pairs and pairs with nothing in
    each other's placement column).
    """
    xy = {oid: np.ascontiguousarray(pts[:, :2], dtype=np.float64) for oid, pts in fld.points.items()}
    yrow0, yrow_min, yrow_max, xcol0, xcol_min, xcol_max = {}, {}, {}, {}, {}, {}
    for oid, pts in xy.items():
        c = _cells(pts, cell)
        if len(c) == 0:
            yrow0[oid], yrow_min[oid], yrow_max[oid] = 0, np.array([np.inf]), np.array([-np.inf])
            xcol0[oid], xcol_min[oid], xcol_max[oid] = 0, np.array([np.inf]), np.array([-np.inf])
            continue
        yrow0[oid], yrow_min[oid], yrow_max[oid] = _edge_profile(c, 0, 1, cell)  # min/max x per y-row
        xcol0[oid], xcol_min[oid], xcol_max[oid] = _edge_profile(c, 1, 0, cell)  # min/max y per x-col
    lows = {oid: pts.min(axis=0) for oid, pts in xy.items()}
    highs = {oid: pts.max(axis=0) for oid, pts in xy.items()}
    base_z: dict[str, float] = {}
    for oid in fld.points:
        support = fld.support_map.get(oid)
        base_z[oid] = (
            float(fld.points[support][:, 2].max())
            if support is not None and support in fld.points
            else float(cfg.table_z)
        )
    pairs: list[tuple[str, str]] = []
    ids = fld.collide_ids
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if frozenset((a, b)) in fld.exempt_pairs:
                continue
            in_column = bool((fld.points[b][:, 2] >= base_z[a] - cfg.distance_3d_threshold).any()) or bool(
                (fld.points[a][:, 2] >= base_z[b] - cfg.distance_3d_threshold).any()
            )
            if in_column:
                pairs.append((a, b))
    return _RelaxPrep(
        name=fld.name,
        lows=lows,
        highs=highs,
        contain_ids=list(fld.contain_ids),
        pairs=pairs,
        yrow0=yrow0,
        yrow_min=yrow_min,
        yrow_max=yrow_max,
        xcol0=xcol0,
        xcol_min=xcol_min,
        xcol_max=xcol_max,
    )


def _axis_sep(a0, a_min, a_max, b0, b_min, b_max, rel_perp, da_along, db_along, cell) -> float:
    """Signed clearance between two edge profiles along one axis, over shared bins.

    The cells are rigid to the object (fixed at init; the object then moves freely,
    off the world grid), so at comparison time the two lattices are offset along the
    binning axis by ``rel_perp/cell = n + f``, a FRACTIONAL number of bins. A B-bin
    therefore straddles two A-bins -- overlapping shift ``n`` by ``(1-f)`` of a bin and
    shift ``n+1`` by ``f`` -- and the tighter (min) facing distance is kept. ``f == 0``
    means the two happen to be aligned along this axis, and only shift ``n`` is a real
    overlap (matching ``n+1`` there would read a merely-adjacent object as touching).

    ``rel_perp`` is B's minus A's displacement along the BINNING axis. ``da_along`` /
    ``db_along`` are the displacements along the MEASURED axis, added to the (init,
    disp-0) profile edges so the distance reflects where the objects actually are.
    Empty bins are +/-inf and drop out; +inf means no shared bin under any shift.
    """
    q = rel_perp / cell
    n = int(np.floor(q))
    f = q - n
    if f < 1e-9:
        shifts = (n,)
    elif f > 1.0 - 1e-9:
        shifts = (n + 1,)
    else:
        shifts = (n, n + 1)
    len_a = a_min.shape[0]
    len_b = b_min.shape[0]
    best = np.inf
    for shift in shifts:  # A-bin i is compared with B-bin (i - shift)
        i0 = max(a0, b0 + shift)
        i1 = min(a0 + len_a, b0 + shift + len_b)
        if i0 >= i1:
            continue
        aa = slice(i0 - a0, i1 - a0)
        bb = slice(i0 - shift - b0, i1 - shift - b0)
        a_lo, a_hi = a_min[aa] + da_along, a_max[aa] + da_along
        b_lo, b_hi = b_min[bb] + db_along, b_max[bb] + db_along
        # Interval signed distance per row: max(a_lo - b_hi, b_lo - a_hi) - cell (the
        # -cell folds in both cells' +/- half-widths). Empty rows -> +inf, drop out.
        row_sep = np.maximum(a_lo - b_hi, b_lo - a_hi) - cell
        m = float(row_sep.min())
        if m < best:
            best = m
    return best


def _frozen_axes(constraints: list[dict], known: set[str]) -> tuple[set, set]:
    """Pairs whose x (resp. y) is frozen because the two are DIRECTLY rigidly related.

    Frozen means: the collision must not try to separate this pair along that axis,
    because a force there cancels in their shared DOF (see _pair_clearance). The test
    is a DIRECT relation between the two objects -- both members of one
    ``in_same_*_line`` constraint, or an ``on_top_of`` / ``in_holder`` pair -- NOT
    merely sharing a DOF transitively through the union-find, and NOT just one object
    happening to sit in some line. Two rows that only share an anchor do not freeze
    each other's cross members.
    """
    x_frozen: set = set()
    y_frozen: set = set()
    for relation in constraints:
        if not isinstance(relation, dict):
            continue
        kind = str(relation.get("type"))
        if kind in _RIGID_BOTH:
            a, b = str(relation.get("object")), str(relation.get(_RIGID_BOTH[kind]))
            if a in known and b in known:
                x_frozen.add(frozenset((a, b)))
                y_frozen.add(frozenset((a, b)))
        elif kind in _SHARED_LINE_AXIS:
            members = [m for m in (str(v) for v in relation.get("objects", [])) if m in known]
            target = x_frozen if _SHARED_LINE_AXIS[kind] == "x" else y_frozen
            for i, a in enumerate(members):
                for b in members[i + 1 :]:
                    target.add(frozenset((a, b)))
    return x_frozen, y_frozen


def _swept_collision_forces(preps, disp: dict[str, np.ndarray], gap: float, cell: float, frozen=None):
    """Per-object physical separation force, plus the surviving violations.

    ``frozen`` is ``(x_frozen_pairs, y_frozen_pairs)`` from :func:`_frozen_axes`; a
    pair listed there is not separated along that axis. ``None`` freezes nothing.
    """
    x_frozen, y_frozen = frozen if frozen is not None else (frozenset(), frozenset())
    forces: dict[str, np.ndarray] = {oid: np.zeros(2) for oid in disp}
    rows: list[dict[str, object]] = []
    worst = 0.0
    for prep in preps:
        for a, b in prep.pairs:
            da, db = disp[a], disp[b]
            lo_a, hi_a = prep.lows[a] + da, prep.highs[a] + da
            lo_b, hi_b = prep.lows[b] + db, prep.highs[b] + db
            # AABB early-out: >= gap of clear space on either axis means clear. Padded
            # by a cell because the cell union can overhang the point bbox by that much.
            if max(lo_a[0] - hi_b[0], lo_b[0] - hi_a[0]) >= gap + cell:
                continue
            if max(lo_a[1] - hi_b[1], lo_b[1] - hi_a[1]) >= gap + cell:
                continue
            key = frozenset((a, b))
            mov_x = key not in x_frozen
            mov_y = key not in y_frozen
            ca = 0.5 * (prep.lows[a] + prep.highs[a]) + da
            cb = 0.5 * (prep.lows[b] + prep.highs[b]) + db
            # Per-axis shape-aware clearance; +inf when the axis is frozen or the
            # objects share no band there. sep_x is finite only if their y-extents
            # overlap (an x-push is then meaningful), sep_y only if x-extents overlap.
            sep_x = (
                _axis_sep(
                    prep.yrow0[a],
                    prep.yrow_min[a],
                    prep.yrow_max[a],
                    prep.yrow0[b],
                    prep.yrow_min[b],
                    prep.yrow_max[b],
                    db[1] - da[1],
                    da[0],
                    db[0],
                    cell,
                )
                if mov_x
                else np.inf
            )
            sep_y = (
                _axis_sep(
                    prep.xcol0[a],
                    prep.xcol_min[a],
                    prep.xcol_max[a],
                    prep.xcol0[b],
                    prep.xcol_min[b],
                    prep.xcol_max[b],
                    db[0] - da[0],
                    da[1],
                    db[1],
                    cell,
                )
                if mov_y
                else np.inf
            )
            finite = [s for s in (sep_x, sep_y) if np.isfinite(s)]
            if finite:
                # Gate on the axis they are FURTHEST from touching on: if that reaches
                # the gap they are apart. (Two objects far in x but overlapping in y
                # have sep_y = inf -- no shared x-column -- so this never fires on them.)
                clearance = max(finite)
            elif mov_x or mov_y:  # no shared band on a movable axis: corner to corner
                xg = max(lo_a[0] - hi_b[0], lo_b[0] - hi_a[0], 0.0)
                yg = max(lo_a[1] - hi_b[1], lo_b[1] - hi_a[1], 0.0)
                clearance = float(np.hypot(xg, yg))
            else:  # both axes frozen (fused pair past the exemption): any push cancels
                continue
            deficit = gap - clearance
            if deficit <= 0.0:
                continue  # gated: at least `gap` apart on some axis -> not colliding
            if finite:
                # Push EVERY movable axis still inside the gap -- both, when both are.
                # Whichever reaches the gap first lifts the gate, so a normal contact
                # clears on its shallow axis while a wedged pair (shallow axis blocked
                # at the table edge) staggers out along the free axis.
                if np.isfinite(sep_x):
                    m = K_COLLIDE * (gap - sep_x) * (-1.0 if ca[0] < cb[0] else 1.0)
                    forces[a][0] += m
                    forces[b][0] -= m
                if np.isfinite(sep_y):
                    m = K_COLLIDE * (gap - sep_y) * (-1.0 if ca[1] < cb[1] else 1.0)
                    forces[a][1] += m
                    forces[b][1] -= m
            else:  # corner: push along the centre line, projected onto the free axes
                delta = (ca - cb) * np.array([float(mov_x), float(mov_y)])
                dist = float(np.linalg.norm(delta))
                dirv = (
                    delta / dist if dist > 1e-9 else (np.array([1.0, 0.0]) if mov_x else np.array([0.0, 1.0]))
                )
                push = K_COLLIDE * deficit * dirv
                forces[a] += push
                forces[b] -= push
            worst = max(worst, deficit)
            rows.append({"field": prep.name, "objects": [a, b], "shortfall_m": float(deficit)})
    return forces, rows, worst


# ---------------------------------------------------------------------------
# The two new forces
# ---------------------------------------------------------------------------


def _boundary_forces(
    preps,
    disp: dict[str, np.ndarray],
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    k_bound: float,
    f_min: float,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]], float]:
    """Physical inward force per object, axis-decomposed, with a magnitude floor.

    A violation on an axis produces an inward force on THAT axis only (x past the
    edge -> x back, y -> y, a corner -> both). Its magnitude is the soft-wall
    ``k_bound * overshoot`` but never less than ``f_min``: that floor is what lets a
    strayed object win against internal resistance and always reach the margin line.
    Inside the margin the force is exactly zero -- the object is dragged *to* the
    line and no further, so an infeasible scene oscillates about it.
    """
    forces: dict[str, np.ndarray] = {oid: np.zeros(2) for oid in disp}
    rows: list[dict[str, object]] = []
    worst = 0.0
    for prep in preps:
        for oid in prep.contain_ids:
            low = prep.lows[oid] + disp[oid]
            high = prep.highs[oid] + disp[oid]
            under = np.maximum(allowed_min - low, 0.0)  # pokes past the min edge
            over = np.maximum(high - allowed_max, 0.0)  # pokes past the max edge
            force = np.zeros(2)
            for axis in (0, 1):
                if under[axis] > 0.0:  # push toward +axis (into the table)
                    force[axis] += max(k_bound * under[axis], f_min)
                elif over[axis] > 0.0:  # push toward -axis
                    force[axis] -= max(k_bound * over[axis], f_min)
            if force.any():
                forces[oid] += force
            excess = float(max(under.max(), over.max()))
            worst = max(worst, excess)
            if excess > 0.0:
                rows.append({"field": prep.name, "object": oid, "excess_m": excess})
    return forces, rows, worst


def _even_groups(constraints: list[dict], known: set[str]) -> list[tuple[str, list[str], str]]:
    """Ordered evenly_spaced chains with >=3 present members (>=2 gaps to average).

    Each group carries its DSL ``mode``: 'footprint' (equal edge-to-edge clearance,
    the main pipeline's only mode) or 'obj_center' (equal centre spacing).
    """
    groups: list[tuple[str, list[str], str]] = []
    for relation in constraints:
        if not isinstance(relation, dict) or str(relation.get("type")) != "evenly_spaced_from_anchor":
            continue
        axis = str(relation.get("axis", "x"))
        if axis not in ("x", "y"):
            continue
        mode = str(relation.get("mode", "footprint"))
        order = [str(v) for v in relation.get("order", relation.get("objects", []))]
        members = [m for m in order if m in known]
        if len(members) >= 3:
            groups.append((axis, members, mode))
    return groups


def _even_forces(
    groups: list[tuple[str, list[str]]],
    base_lo: dict[str, np.ndarray],
    base_hi: dict[str, np.ndarray],
    disp: dict[str, np.ndarray],
    k_mean: float,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    """Force pulling every FOOTPRINT gap toward the group's mean footprint gap.

    ``evenly_spaced_from_anchor`` is 'footprint' mode in the DSL: the edge-to-edge
    clearance between consecutive objects is what should be equal, NOT their centre
    spacing -- a laptop beside a mouse can have an even footprint gap and a lopsided
    centre gap. So the gap is measured edge to edge, and members are ordered by their
    CURRENT position (not the DSL order, which relax may have reshuffled) so each pair
    is compared with its real spatial neighbour. Each gap is a spring whose rest
    length is the current group mean: wider-than-mean pulls its two objects together,
    narrower pushes them apart, equal and opposite so the row's centre does not drift.
    """
    forces: dict[str, np.ndarray] = {oid: np.zeros(2) for oid in disp}
    report: list[dict[str, object]] = []
    for axis, members, mode in groups:
        ax = 0 if axis == "x" else 1
        lo = {m: base_lo[m][ax] + disp[m][ax] for m in members}
        hi = {m: base_hi[m][ax] + disp[m][ax] for m in members}
        cen = {m: 0.5 * (lo[m] + hi[m]) for m in members}
        order = sorted(members, key=lambda m: cen[m])
        if mode == "obj_center":  # equal centre spacing
            gaps = np.array([cen[order[i + 1]] - cen[order[i]] for i in range(len(order) - 1)])
        else:  # footprint: equal edge-to-edge clearance
            gaps = np.array([lo[order[i + 1]] - hi[order[i]] for i in range(len(order) - 1)])
        mean_gap = float(gaps.mean())
        for i in range(len(order) - 1):
            a_id, b_id = order[i], order[i + 1]
            dev = float(gaps[i] - mean_gap)  # >0: footprint gap too wide -> pull together
            forces[a_id][ax] += k_mean * dev
            forces[b_id][ax] -= k_mean * dev
        report.append(
            {
                "axis": axis,
                "mode": mode,
                "objects": order,
                "mean_gap_m": mean_gap,
                "gap_spread_m": float(gaps.max() - gaps.min()),
            }
        )
    return forces, report


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------


def _base_extents(preps) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per-object bbox low/high at the DSL solution, from the canonical (mesh) field.

    Used for the evenly_spaced footprint gaps, which need object edges, not centres.
    """
    prep = next((p for p in preps if p.name == "mesh"), preps[0])
    return ({oid: prep.lows[oid] for oid in prep.lows}, {oid: prep.highs[oid] for oid in prep.highs})


def relax_layout(
    fields: list[Field],
    constraints: list[dict],
    object_ids: list[str],
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    *,
    cfg: DependencyGraphConfig | None = None,
    gap_m: float = GAP_M,
    cell_m: float = CELL_M,
    n_steps: int = N_STEPS,
    record_every: int = 0,
) -> tuple[dict[str, np.ndarray], RelaxSummary]:
    """Relax the layout by explicit force stepping. Returns per-object XY displacement.

    Same inputs as ``optimize_layout_springs``: ``constraints`` must be the *filled
    relational* DSL (offsets carrying values, relations intact), not the baked
    absolute-``table_xy`` form. ``record_every > 0`` stores a theta snapshot every N
    steps in the summary's ``trajectory`` for visualizing the ripple.
    """
    cfg = cfg or DependencyGraphConfig()
    allowed_min = np.asarray(allowed_min, dtype=np.float64)
    allowed_max = np.asarray(allowed_max, dtype=np.float64)
    object_ids = list(object_ids)
    known = set(object_ids)

    assert_known_constraints(constraints)
    preps = [_prepare_relax(fld, cfg, cell_m) for fld in fields]

    # Reused structure: the per-axis DOF forest (lines fuse one axis, stacks both)
    # and the offset/anchor/even-consecutive springs. Drop the weak drift springs --
    # every object here is anchored to the table, directly or through a chain, so
    # nothing needs a fallback pull toward its DSL origin.
    dof = build_dof_map(object_ids, constraints, hard_lines=True)
    springs = [
        s for s in build_springs(object_ids, constraints, dof, hard_lines=True) if s.kind != "dsl_intent"
    ]
    even = _even_groups(constraints, known)
    frozen = _frozen_axes(constraints, known)
    base_lo, base_hi = _base_extents(preps)

    theta = np.zeros(dof.n_vars, dtype=np.float64)
    trajectory: list[list[float]] = []
    steps_run = 0
    max_force = 0.0

    for step in range(n_steps):
        steps_run = step + 1
        # Total PHYSICAL force per DOF. Spring force is -gradient; collision is a
        # gradient too (weighted, negated); boundary and even are already physical.
        _e_spring, spring_grad = _spring_energy_grad(theta, springs)
        force = -spring_grad

        disp = _displacements(theta, dof, object_ids)
        # Aim past the judged gap so the penalty residual lands in the margin.
        f_col, _rows, _worst = _swept_collision_forces(preps, disp, gap_m + COLLIDE_MARGIN_M, cell_m, frozen)
        f_bnd, _brows, _bworst = _boundary_forces(preps, disp, allowed_min, allowed_max, K_BOUND, F_MIN_BOUND)
        f_even, _ereport = _even_forces(even, base_lo, base_hi, disp, K_EVEN_MEAN)

        obj_force = {oid: f_col[oid] + f_bnd[oid] + f_even[oid] for oid in object_ids}
        _scatter(obj_force, dof, force)  # sum object forces onto their (fused) DOFs

        max_force = float(np.abs(force).max()) if force.size else 0.0
        if record_every and step % record_every == 0:
            trajectory.append(theta.tolist())
        # Stop the step the layout is clean at the TRUE gap: the collision pass aimed
        # at gap + margin, so a padded deficit within the margin means the real gap is
        # already met. (max_force never reaches zero -- the collision/spring balance
        # jitters sub-mm forever -- so a force threshold would never fire.)
        if _worst <= COLLIDE_MARGIN_M and _bworst <= 0.0:
            break

        theta = theta + np.clip(STEP_COEF * force, -MAX_STEP_M, MAX_STEP_M)

    disp = _displacements(theta, dof, object_ids)
    # Verdict at the TRUE thresholds -- no solve margin here, the referee forgives
    # nothing. "residual" is honest: an infeasible scene leaves contact/overshoot.
    _f, violations, worst_col = _swept_collision_forces(preps, disp, gap_m, cell_m, frozen)
    _bf, excess, worst_bnd = _boundary_forces(preps, disp, allowed_min, allowed_max, K_BOUND, F_MIN_BOUND)
    _fe, even_report = _even_forces(even, base_lo, base_hi, disp, K_EVEN_MEAN)
    status = "relaxed" if not violations and not excess else "residual"

    summary = RelaxSummary(
        status=status,
        steps=steps_run,
        max_displacement_m=max((float(np.linalg.norm(v)) for v in disp.values()), default=0.0),
        max_violation_m=float(max(worst_col, worst_bnd)),
        max_force=max_force,
        displacements={oid: value.tolist() for oid, value in sorted(disp.items())},
        violations=violations,
        boundary_excess=excess,
        even_gaps=even_report,
        trajectory=trajectory,
        reason=""
        if status == "relaxed"
        else "explicit relaxation left contact/overshoot (likely infeasible scene)",
    )
    return disp, summary
