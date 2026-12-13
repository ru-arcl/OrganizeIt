"""Unified XY layout optimization for streamline v2 (Step I / Step J).

The layout produced by the metric DSL is only an *intent*: objects can overlap
each other and can sit off the tabletop. Historically those two defects were
repaired by two separate loops -- a greedy per-pair DSL scalar edit
(``_refine_filled_layout_dsl``) and a whole-layout / per-component shift
(``_keep_layout_inside_table``) -- run alternately. Each loop has a fixed point;
together they often have none, and neither can move a *single* object back onto
the table. That is what this module replaces.

Here both defects are one problem: find a per-object XY displacement that

* removes every planner "goal block" violation (the exact predicate the v0703
  dependency solver uses: blocker points inside the target's XY footprint cells
  within a slab above the target's resting surface),
* keeps every object inside the tabletop bounds,
* holds in **every geometry field at once** -- the reconstructed-mesh field and
  the real partial-point-cloud field -- because the solver consumes both,
* and stays as close as possible to the DSL intent.

Objects that are stacked (``on_top_of``) or held (``in_holder``) form rigid
groups and translate together, so a repair never dismantles a stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from organize_it.modules.dependency_teleport_planner_v2 import DependencyGraphConfig


DEFAULT_MAX_ITERS = 400
DEFAULT_DAMPING = 0.6
ALIGNMENT_RELAXATION = 0.15
POLISH_SCALES = (0.9, 0.75, 0.5, 0.25)

# The planner asks a *quantized* question -- "does a blocker point land in a cell
# the target also occupies?" -- so two objects 3mm apart can still share a 5mm
# cell and read as blocking. Merely un-overlapping the point clouds therefore
# leaves the layout balanced on a knife edge, where a rounding difference (the
# solver robust-filters the real cloud before transforming it, we filter after)
# flips the verdict. Demand a real gap instead: above the cell diagonal (7.07mm)
# no two points can share a cell, whatever the rounding.
SAFETY_GAP_M = 0.012

# How close two complete meshes may come in 3D before the physics that actually
# sets the objects down calls it a penetration.
CLEARANCE_3D_M = 0.01


@dataclass
class Field:
    """One geometry field (mesh or real partial cloud) to keep valid."""

    name: str
    points: dict[str, np.ndarray]
    # ids whose pairwise collisions matter
    collide_ids: list[str]
    # ids that must stay inside the tabletop bounds
    contain_ids: list[str]
    support_map: dict[str, str]
    exempt_pairs: set[frozenset]
    # Also forbid real 3D interpenetration, not just blocking in the planner's
    # ground slab. Only meaningful where the geometry is complete (the meshes):
    # the planner's slab sees a lamp as its base and would happily park a bottle
    # under the shade, which physics then refuses to place. Partial clouds are
    # surface fragments, so a 3D proximity test on them would fire on nothing.
    check_3d: bool = False


@dataclass
class UnifiedLayoutSummary:
    status: str
    iterations: int
    restarts: int
    max_displacement_m: float
    displacements: dict[str, list[float]] = field(default_factory=dict)
    violations: list[dict[str, object]] = field(default_factory=list)
    boundary_excess: list[dict[str, object]] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "version": 1,
            "method": "unified_layout_optimization",
            "status": self.status,
            "iterations": self.iterations,
            "restarts": self.restarts,
            "max_displacement_m": self.max_displacement_m,
            "displacements": self.displacements,
            "violations": self.violations,
            "boundary_excess": self.boundary_excess,
            "reason": self.reason,
        }


@dataclass
class _PreparedPair:
    a_id: str
    b_id: str
    # Points of each object that sit in the *other's* blocking slab. Z never
    # changes under an XY translation, so these subsets are computed once.
    b_in_a_slab: np.ndarray
    a_in_b_slab: np.ndarray


@dataclass
class _PreparedField:
    name: str
    xy: dict[str, np.ndarray]
    centres: dict[str, np.ndarray]
    lows: dict[str, np.ndarray]
    highs: dict[str, np.ndarray]
    trees: dict[str, object]
    pairs: list[_PreparedPair]
    contain_ids: list[str]
    check_3d: bool = False
    xyz: dict[str, np.ndarray] = field(default_factory=dict)
    trees_3d: dict[str, object] = field(default_factory=dict)


def _slab_mask(z: np.ndarray, base_z: float, cfg: DependencyGraphConfig) -> np.ndarray:
    """Everything at or above the object's resting surface -- the whole column it
    must be lowered through, not a fixed slab above the table."""
    return z >= base_z - cfg.distance_3d_threshold


def _prepare_field(fld: Field, cfg: DependencyGraphConfig) -> _PreparedField:
    from scipy.spatial import cKDTree

    xy = {
        object_id: np.ascontiguousarray(pts[:, :2], dtype=np.float64) for object_id, pts in fld.points.items()
    }
    base_z: dict[str, float] = {}
    for object_id in fld.points:
        support_id = fld.support_map.get(object_id)
        base_z[object_id] = (
            float(fld.points[support_id][:, 2].max())
            if support_id is not None and support_id in fld.points
            else float(cfg.table_z)
        )
    pairs: list[_PreparedPair] = []
    ids = fld.collide_ids
    for i, a_id in enumerate(ids):
        for b_id in ids[i + 1 :]:
            if frozenset((a_id, b_id)) in fld.exempt_pairs:
                continue
            # Every point of each object, at every height -- not just the ones near
            # the table. The objects are set down from above, so an overhang is as
            # much of an obstruction as something lying on the table: a bottle placed
            # under a lamp's shade cannot be lowered into place, however much clear
            # floor it has. Stacks and holders are exempt pairs, so this does not
            # fight the layouts that are *meant* to be vertical.
            b_slab = _slab_mask(fld.points[b_id][:, 2], base_z[a_id], cfg)
            a_slab = _slab_mask(fld.points[a_id][:, 2], base_z[b_id], cfg)
            if not bool(b_slab.any()) and not bool(a_slab.any()):
                continue
            pairs.append(
                _PreparedPair(
                    a_id=a_id,
                    b_id=b_id,
                    b_in_a_slab=xy[b_id][b_slab],
                    a_in_b_slab=xy[a_id][a_slab],
                )
            )
    xyz = (
        {object_id: np.ascontiguousarray(pts, dtype=np.float64) for object_id, pts in fld.points.items()}
        if fld.check_3d
        else {}
    )
    return _PreparedField(
        name=fld.name,
        xy=xy,
        centres={object_id: pts.mean(axis=0) for object_id, pts in xy.items()},
        lows={object_id: pts.min(axis=0) for object_id, pts in xy.items()},
        highs={object_id: pts.max(axis=0) for object_id, pts in xy.items()},
        trees={object_id: cKDTree(pts) for object_id, pts in xy.items()},
        pairs=pairs,
        contain_ids=list(fld.contain_ids),
        check_3d=fld.check_3d,
        xyz=xyz,
        trees_3d={object_id: cKDTree(pts) for object_id, pts in xyz.items()},
    )


def _pair_violation(
    prep: _PreparedField,
    pair: _PreparedPair,
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    gap: float,
) -> dict[str, object] | None:
    """Is this pair closer than the safety gap, and by how much?

    The clouds are queried in the frame of the *other* object, so the KD-trees
    built at preparation time stay valid however far the pair has been moved.
    """
    near: list[np.ndarray] = []
    shift = delta_b - delta_a
    if len(pair.b_in_a_slab):
        query = pair.b_in_a_slab + shift
        dist, _index = prep.trees[pair.a_id].query(query, k=1, distance_upper_bound=gap)
        hit = np.isfinite(dist)
        if bool(hit.any()):
            near.append(query[hit] + delta_a)  # back to world
    if len(pair.a_in_b_slab):
        query = pair.a_in_b_slab - shift
        dist, _index = prep.trees[pair.b_id].query(query, k=1, distance_upper_bound=gap)
        hit = np.isfinite(dist)
        if bool(hit.any()):
            near.append(query[hit] + delta_b)
    if prep.check_3d:
        query = prep.xyz[pair.b_id] + np.array([shift[0], shift[1], 0.0])
        dist, _index = prep.trees_3d[pair.a_id].query(query, k=1, distance_upper_bound=CLEARANCE_3D_M)
        hit = np.isfinite(dist)
        if bool(hit.any()):
            near.append(query[hit][:, :2] + delta_a)
    if not near:
        return None
    region = np.vstack(near)
    return {
        "field": prep.name,
        "objects": [pair.a_id, pair.b_id],
        "blocking_points": int(len(region)),
        "region_min": region.min(axis=0).astype(float).tolist(),
        "region_max": region.max(axis=0).astype(float).tolist(),
    }


def _separation_push(
    violation: dict[str, object],
    prep: _PreparedField,
    deltas_by_object: dict[str, np.ndarray],
    gap: float,
) -> tuple[str, str, np.ndarray]:
    """Minimum translation that pulls the pair apart by at least the safety gap.

    The too-close region's extent along an axis is how far the pair must separate
    along that axis; take the cheaper axis and add the gap on top.
    """
    a_id, b_id = [str(value) for value in violation["objects"]]
    region_min = np.asarray(violation["region_min"], dtype=np.float64)
    region_max = np.asarray(violation["region_max"], dtype=np.float64)
    extent = np.maximum(region_max - region_min, 0.0)
    axis = int(np.argmin(extent))
    amount = float(extent[axis]) + gap
    a_centre = prep.centres[a_id] + deltas_by_object[a_id]
    b_centre = prep.centres[b_id] + deltas_by_object[b_id]
    direction = 1.0 if float(b_centre[axis] - a_centre[axis]) >= 0.0 else -1.0
    push = np.zeros(2, dtype=np.float64)
    push[axis] = direction * amount
    return a_id, b_id, push


def _boundary_excess(
    preps: list[_PreparedField],
    deltas_by_object: dict[str, np.ndarray],
    group_of: dict[str, int],
    n_groups: int,
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Per-group shift that pulls each group's footprint back inside the table."""
    shifts = np.zeros((n_groups, 2), dtype=np.float64)
    rows: list[dict[str, object]] = []
    lows = np.full((n_groups, 2), np.inf)
    highs = np.full((n_groups, 2), -np.inf)
    for prep in preps:
        for object_id in prep.contain_ids:
            g = group_of[object_id]
            delta = deltas_by_object[object_id]
            lows[g] = np.minimum(lows[g], prep.lows[object_id] + delta)
            highs[g] = np.maximum(highs[g], prep.highs[object_id] + delta)
    room = allowed_max - allowed_min
    for g in range(n_groups):
        if not np.isfinite(lows[g]).all():
            continue
        size = highs[g] - lows[g]
        if np.any(size > room + 1e-6):
            rows.append(
                {
                    "group": g,
                    "size_xy": size.tolist(),
                    "room_xy": room.tolist(),
                    "reason": "group larger than tabletop",
                }
            )
            continue
        for axis in range(2):
            if lows[g, axis] < allowed_min[axis]:
                shifts[g, axis] = allowed_min[axis] - lows[g, axis]
            elif highs[g, axis] > allowed_max[axis]:
                shifts[g, axis] = allowed_max[axis] - highs[g, axis]
    return shifts, rows


def _per_object(deltas: np.ndarray, group_of: dict[str, int]) -> dict[str, np.ndarray]:
    return {object_id: deltas[g] for object_id, g in group_of.items()}


def _evaluate(
    preps: list[_PreparedField],
    deltas: np.ndarray,
    group_of: dict[str, int],
    n_groups: int,
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    gap: float,
) -> tuple[dict[str, np.ndarray], list[dict[str, object]], np.ndarray, list[dict[str, object]]]:
    by_object = _per_object(deltas, group_of)
    violations: list[dict[str, object]] = []
    for prep in preps:
        for pair in prep.pairs:
            row = _pair_violation(prep, pair, by_object[pair.a_id], by_object[pair.b_id], gap)
            if row is not None:
                violations.append(row)
    shifts, excess = _boundary_excess(preps, by_object, group_of, n_groups, allowed_min, allowed_max)
    return by_object, violations, shifts, excess


def optimize_layout_xy(
    fields: list[Field],
    align_groups: list[tuple[str, list[str]]],
    rigid_groups: list[set[str]],
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    *,
    cfg: DependencyGraphConfig | None = None,
    max_iters: int = DEFAULT_MAX_ITERS,
    gap_m: float = SAFETY_GAP_M,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], UnifiedLayoutSummary]:
    """Solve for per-object XY displacements making every field valid.

    Returns the displacement per object (2-vector, metres) and a summary. Raises
    RuntimeError only when the layout is geometrically infeasible (an object or
    stack that cannot fit the tabletop at all).
    """
    cfg = cfg or DependencyGraphConfig()
    allowed_min = np.asarray(allowed_min, dtype=np.float64)
    allowed_max = np.asarray(allowed_max, dtype=np.float64)
    preps = [_prepare_field(fld, cfg) for fld in fields]

    group_of: dict[str, int] = {}
    for index, group in enumerate(rigid_groups):
        for object_id in group:
            group_of[object_id] = index
    n_groups = len(rigid_groups)

    rng = np.random.default_rng(seed)
    best: tuple[tuple[int, float], np.ndarray, list, list] | None = None

    for restart in range(3):
        deltas = np.zeros((n_groups, 2), dtype=np.float64)
        if restart == 1:
            # Nudge every group away from the table centre: breaks the symmetric
            # deadlocks where a pair keeps swapping which side it separates on.
            centre = (allowed_min + allowed_max) * 0.5
            for g in range(n_groups):
                members = [m for m in sorted(rigid_groups[g]) if m in preps[0].centres]
                if not members:
                    continue
                away = np.mean([preps[0].centres[m] for m in members], axis=0) - centre
                norm = float(np.linalg.norm(away))
                if norm > 1e-6:
                    deltas[g] = away / norm * 0.01
        elif restart == 2:
            deltas = rng.normal(scale=0.01, size=(n_groups, 2))

        gap = gap_m
        for iteration in range(max_iters):
            by_object, violations, shifts, excess = _evaluate(
                preps, deltas, group_of, n_groups, allowed_min, allowed_max, gap
            )
            if excess:
                # A rigid group is physically larger than the tabletop, so no XY
                # translation can ever contain it (e.g. a degenerate thin-object
                # reconstruction stretched into a long sliver). The optimizer cannot
                # fix this; return the best-effort (un-translated) layout marked
                # "infeasible" instead of aborting the whole scene. Callers treat any
                # non-"clean" status as degraded and keep the result; the offline
                # verifier is the referee.
                summary = _summary(
                    "infeasible",
                    iteration,
                    restart,
                    deltas,
                    group_of,
                    rigid_groups,
                    violations,
                    excess,
                    reason="rigid_group_larger_than_tabletop",
                )
                return _deltas_per_object(deltas, group_of), summary
            score = (len(violations), float(np.abs(shifts).sum()))
            if best is None or score < best[0]:
                best = (score, deltas.copy(), violations, excess)
            if not violations and not np.any(np.abs(shifts) > 1e-6):
                summary = _summary("clean", iteration, restart, deltas, group_of, rigid_groups, [], [])
                return _deltas_per_object(deltas, group_of), summary

            push = np.zeros((n_groups, 2), dtype=np.float64)
            counts = np.zeros(n_groups, dtype=np.float64)
            for violation in violations:
                prep = next(p for p in preps if p.name == violation["field"])
                a_id, b_id, mtv = _separation_push(violation, prep, by_object, gap)
                ga, gb = group_of[a_id], group_of[b_id]
                if ga == gb:
                    continue
                push[ga] -= mtv * 0.5
                push[gb] += mtv * 0.5
                counts[ga] += 1
                counts[gb] += 1
            counts = np.maximum(counts, 1.0)
            deltas += DEFAULT_DAMPING * push / counts[:, None]

            # Alignment intent is soft and must never compete with a hard
            # constraint: a row whose members need very different pull-backs
            # cannot stay a row, and forcing it to try never converges. So only
            # groups that are currently free of collisions and inside the table
            # get pulled back toward their row.
            busy = {group_of[str(row["objects"][0])] for row in violations} | {
                group_of[str(row["objects"][1])] for row in violations
            }
            busy |= {g for g in range(n_groups) if np.any(np.abs(shifts[g]) > 1e-6)}
            for axis_name, members in align_groups:
                axis = 0 if axis_name == "x" else 1
                groups = sorted({group_of[m] for m in members if m in group_of and group_of[m] not in busy})
                if len(groups) < 2:
                    continue
                mean = float(np.mean([deltas[g][axis] for g in groups]))
                for g in groups:
                    deltas[g, axis] += ALIGNMENT_RELAXATION * (mean - deltas[g, axis])

            # Table containment is hard: apply it last so it always wins.
            deltas += shifts

    assert best is not None
    _score, deltas, violations, excess = best
    summary = _summary(
        "failed",
        max_iters,
        2,
        deltas,
        group_of,
        rigid_groups,
        violations,
        excess,
        reason="did not converge to a violation-free layout",
    )
    return _deltas_per_object(deltas, group_of), summary


def _deltas_per_object(deltas: np.ndarray, group_of: dict[str, int]) -> dict[str, np.ndarray]:
    return {object_id: deltas[g].astype(np.float64).copy() for object_id, g in group_of.items()}


def _summary(
    status: str,
    iterations: int,
    restarts: int,
    deltas: np.ndarray,
    group_of: dict[str, int],
    rigid_groups: list[set[str]],
    violations: list[dict[str, object]],
    excess: list[dict[str, object]],
    reason: str = "",
) -> UnifiedLayoutSummary:
    per_object = _deltas_per_object(deltas, group_of)
    max_disp = max((float(np.linalg.norm(value)) for value in per_object.values()), default=0.0)
    return UnifiedLayoutSummary(
        status=status,
        iterations=iterations,
        restarts=restarts,
        max_displacement_m=max_disp,
        displacements={object_id: value.tolist() for object_id, value in sorted(per_object.items())},
        violations=violations,
        boundary_excess=excess,
        reason=reason,
    )


def polish_towards_intent(
    fields: list[Field],
    deltas_per_object: dict[str, np.ndarray],
    rigid_groups: list[set[str]],
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    *,
    cfg: DependencyGraphConfig | None = None,
    gap_m: float = SAFETY_GAP_M,
) -> dict[str, np.ndarray]:
    """Shrink the displacement back toward the DSL intent while staying valid."""
    cfg = cfg or DependencyGraphConfig()
    preps = [_prepare_field(fld, cfg) for fld in fields]
    group_of: dict[str, int] = {}
    for index, group in enumerate(rigid_groups):
        for object_id in group:
            group_of[object_id] = index
    n_groups = len(rigid_groups)
    deltas = np.zeros((n_groups, 2), dtype=np.float64)
    for object_id, value in deltas_per_object.items():
        deltas[group_of[object_id]] = value

    for scale in POLISH_SCALES:
        candidate = deltas * scale
        _by_object, violations, shifts, excess = _evaluate(
            preps, candidate, group_of, n_groups, np.asarray(allowed_min), np.asarray(allowed_max), gap_m
        )
        if not violations and not excess and not np.any(np.abs(shifts) > 1e-6):
            return _deltas_per_object(candidate, group_of)
    return deltas_per_object


def validate_layout(
    fields: list[Field],
    rigid_groups: list[set[str]],
    allowed_min: np.ndarray,
    allowed_max: np.ndarray,
    *,
    cfg: DependencyGraphConfig | None = None,
    gap_m: float = SAFETY_GAP_M,
) -> tuple[list[dict[str, object]], np.ndarray]:
    """Check an already-built layout against every criterion. Returns (violations, boundary shifts)."""
    cfg = cfg or DependencyGraphConfig()
    preps = [_prepare_field(fld, cfg) for fld in fields]
    group_of = {object_id: index for index, group in enumerate(rigid_groups) for object_id in group}
    deltas = np.zeros((len(rigid_groups), 2), dtype=np.float64)
    _by_object, violations, shifts, excess = _evaluate(
        preps, deltas, group_of, len(rigid_groups), np.asarray(allowed_min), np.asarray(allowed_max), gap_m
    )
    return violations + list(excess), shifts


def rigid_groups_from_relations(
    object_ids: list[str],
    pairs: list[tuple[str, str]],
) -> list[set[str]]:
    """Connected components over stack / holder relations: these move together."""
    parent = {object_id: object_id for object_id in object_ids}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for a_id, b_id in pairs:
        if a_id not in parent or b_id not in parent:
            continue
        ra, rb = find(a_id), find(b_id)
        if ra != rb:
            parent[ra] = rb

    groups: dict[str, set[str]] = {}
    for object_id in object_ids:
        groups.setdefault(find(object_id), set()).add(object_id)
    return list(groups.values())
