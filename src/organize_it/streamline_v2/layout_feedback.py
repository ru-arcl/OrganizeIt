"""Closed-loop layout deviation detection + fine-tune for Step P1's refine phase.

Step P1 teleports the scene, then (best-effort) re-perceives its own placement and
fine-tunes it in the same simulation. This module provides that closed loop:

* :func:`detect_layout_deviation` measures how well each optimized-DSL relational
  constraint was completed, from the RGB-D + per-object masks P1 captured
  (``debug_p1/executed_{segmentation.pkl,depth.npy}``). Perception-only: every
  object position is back-projected from the observed masked depth with the scene's
  standard camera calibration (``current_intrinsics.yaml`` / ``current_extrinsics``),
  exactly like every other perception step -- we never read ground-truth sim poses.
* :func:`compute_leaf_nudges` turns line-alignment deviations into corrective world
  nudges for **every** off-line leaf end object, and :func:`compute_axis_rotations`
  turns ``align_axis`` orientation deviations into an in-place yaw for **every** mis-
  oriented object -- neither is budget-capped (asking for a line / an axis means the
  whole thing should line up).
* :func:`plan_refine_nudges` is the callback P1's teleport invokes after placement:
  it computes the corrections, then **drops any that would newly collide** with
  another object -- collision judged purely from the perceived point clouds (convex
  footprint hulls), never sim ground truth. :func:`finalize_feedback` writes the
  after report.

Object footprint + orientation come from the standardized (``robust_inlier_points``)
per-object point cloud; orientation is the **min-area 2D bounding box** long edge
(:func:`_oriented_long_axis_xy`), the same primitive GT-SEG / real_pt_transform use,
not a PCA principal axis.

Constraints measured (deviation, worst-first):

* ``in_same_horizontal_line`` -> spread of member centres along **y** (world x is
  horizontal, so a horizontal line shares y).
* ``in_same_vertical_line``   -> spread of member centres along **x**.
* ``align_axis`` horizontal/vertical -> angle between the object's min-area-box long
  edge and the target world axis (skipped for ~round objects, ratio < MIN_AXIS_RATIO).
* ``evenly_spaced_from_anchor`` -> non-uniformity of consecutive gaps (footprint
  edge-to-edge or centre-to-centre) along the group axis.

``on_top_of`` upper objects are excluded from measurement (and never nudged) -- a
stacked object's placement is dictated by its base and its mask is often occluded,
so we do not grade its compliance; its base object is still measured normally.
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from organize_it.modules.masked_depth_pointcloud import backproject_world, robust_inlier_points

from .artifacts import (
    OPTIMIZED_RELATIONAL_DSL_NAME,
    _layout_feedback_dir,
    _layout_opt_dir,
    _write_json,
)

# Debug artifacts P1 leaves for us (kept as literal path parts to avoid coupling).
EXECUTED_SEG_REL = ("debug_p1", "executed_segmentation.pkl")
EXECUTED_DEPTH_REL = ("debug_p1", "executed_depth.npy")

# Default "completed poorly" thresholds (magnitudes above these are flagged in the
# report). These are for *reporting*; the fine-tune selection uses a budget below.
LINE_SPREAD_TOL_M = 0.020  # in_same_line: member spread on the shared axis
ALIGN_ANGLE_TOL_DEG = 15.0  # align_axis: long-axis vs target world axis
EVEN_SPACE_TOL_M = 0.020  # evenly_spaced: gap non-uniformity
MIN_MASK_PIXELS = 25  # ignore near-empty masks

# Alignment corrections -- line position (in_same_horizontal/vertical_line) AND long-
# axis orientation (align_axis horizontal/vertical) -- are applied to EVERY object that
# needs them: asking for a line / an axis means the whole thing should line up, so these
# do not compete for any budget. Small floors still drop corrections too tiny to be
# worth a pick-and-place. ``FIXING_BUDGET`` is reserved for future *non-alignment*
# corrections (e.g. re-spacing) that would draw on a per-scene action budget.
NUDGE_FLOOR_M = 0.005
ALIGN_CORRECT_FLOOR_DEG = 5.0  # align_axis: don't bother re-placing for < this yaw error
# Below this min-area-box aspect ratio the object is ~round/square and its "long axis"
# is ill-defined, so an align_axis correction would just spin it for no visible gain.
MIN_AXIS_RATIO = 1.15


def _load_camera(folder: Path) -> tuple[dict, np.ndarray]:
    intr = yaml.safe_load((folder / "current_intrinsics.yaml").read_text(encoding="utf-8"))
    extr = yaml.safe_load((folder / "current_extrinsics.yaml").read_text(encoding="utf-8"))
    T_world_from_cam = np.asarray(extr["T_world_from_cam"], dtype=np.float32)
    return intr, T_world_from_cam


def _oriented_long_axis_xy(xy_inliers: np.ndarray) -> tuple[float, float]:
    """Min-area 2D bounding box of standardized XY points.

    Returns ``(long_axis_deg in [0, 180), aspect_ratio = long/short)``. The direction
    is read from the box edges (via ``cv2.boxPoints``) so it is independent of the
    OpenCV-version-dependent ``minAreaRect`` angle/size convention. This is the same
    "smallest rectangle that wraps the object" primitive GT-SEG / real_pt_transform
    use -- a far better orientation estimate than a PCA principal axis, whose result
    is skewed by how densely the (single-view, partial) surface is sampled.
    """
    xy = np.asarray(xy_inliers, dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(xy)
    box = cv2.boxPoints(rect).astype(np.float64)
    e01, e12 = box[1] - box[0], box[2] - box[1]
    l01, l12 = float(np.hypot(*e01)), float(np.hypot(*e12))
    long_edge, long_len, short_len = (e01, l01, l12) if l01 >= l12 else (e12, l12, l01)
    long_deg = math.degrees(math.atan2(float(long_edge[1]), float(long_edge[0]))) % 180.0
    return long_deg, long_len / max(short_len, 1e-6)


def executed_object_points(folder: Path) -> dict[str, np.ndarray]:
    """Per-object standardized world-XY point set from the P1 RGB-D + mask capture.

    ``{object_id: (N, 2) float64}`` in world metres, after ``robust_inlier_points``
    outlier rejection. Perception only -- masked depth back-projected with the scene's
    standard calibration, never ground-truth sim poses. Used both for the executed
    footprint measurement and for the refine's perceived-collision gate.
    """
    seg_path = folder.joinpath(*EXECUTED_SEG_REL)
    depth_path = folder.joinpath(*EXECUTED_DEPTH_REL)
    if not seg_path.is_file() or not depth_path.is_file():
        raise FileNotFoundError(
            f"missing P1 executed capture ({seg_path.name} / {depth_path.name}); run Step P1 first"
        )
    with open(seg_path, "rb") as f:
        masks = pickle.load(f)
    depth = np.load(depth_path)
    intr, T_world_from_cam = _load_camera(folder)
    pts_world, valid, _ = backproject_world(depth, intr, T_world_from_cam)

    out: dict[str, np.ndarray] = {}
    for object_id, mask in masks.items():
        m = np.asarray(mask, dtype=bool) & valid
        if int(m.sum()) < MIN_MASK_PIXELS:
            continue
        inliers = robust_inlier_points(pts_world[m].astype(np.float32))  # standardization
        xy = inliers[:, :2].astype(np.float64)
        if len(xy) >= 3:
            out[str(object_id)] = xy
    return out


def executed_footprints(folder: Path) -> dict[str, dict[str, Any]]:
    """Per-object executed footprint from the P1 RGB-D + mask capture.

    Returns ``{object_id: {center_xy, min_xy, max_xy, long_axis_deg, long_axis_ratio,
    n}}`` in world metres. Orientation comes from the min-area 2D bounding box of the
    standardized (robust-inlier) footprint -- see :func:`_oriented_long_axis_xy`.
    """
    points = executed_object_points(folder)
    out: dict[str, dict[str, Any]] = {}
    for object_id, xy in points.items():
        long_axis_deg, ratio = _oriented_long_axis_xy(xy)
        out[object_id] = {
            "center_xy": xy.mean(axis=0).tolist(),
            "min_xy": xy.min(axis=0).tolist(),
            "max_xy": xy.max(axis=0).tolist(),
            "long_axis_deg": long_axis_deg,
            "long_axis_ratio": ratio,
            "n": int(len(xy)),
        }
    return out


def _on_top_uppers(constraints: list[dict]) -> set[str]:
    """Objects sitting on top of another (the ``object`` side of ``on_top_of``)."""
    return {
        str(c["object"])
        for c in constraints
        if isinstance(c, dict) and c.get("type") == "on_top_of" and c.get("object") is not None
    }


def _on_top_bases(constraints: list[dict]) -> set[str]:
    """Objects another object sits on (the ``anchor`` side of ``on_top_of``).

    Re-placing one would lift the whole stack (the top object would fall), so a base
    is never rotated in the fine-tune even though its own footprint is measurable.
    """
    return {
        str(c["anchor"])
        for c in constraints
        if isinstance(c, dict) and c.get("type") == "on_top_of" and c.get("anchor") is not None
    }


def _constraint_anchors(constraints: list[dict]) -> set[str]:
    """Objects that serve as a reference other objects are placed against.

    An anchor of any line / even-space group, or the base (``anchor``) of an
    ``on_top_of``. Nudging one of these would ripple to its dependents, so only
    non-anchor leaves are eligible for the fine-tune.
    """
    anchors: set[str] = set()
    for c in constraints:
        if not isinstance(c, dict):
            continue
        if (
            c.get("type")
            in (
                "in_same_horizontal_line",
                "in_same_vertical_line",
                "evenly_spaced_from_anchor",
                "on_top_of",
            )
            and c.get("anchor") is not None
        ):
            anchors.add(str(c["anchor"]))
    return anchors


def compute_leaf_nudges(folder: Path, *, floor_m: float = NUDGE_FLOOR_M) -> dict[str, list[float]]:
    """Corrective XY nudges (best-effort fine-tune) for leaf end objects.

    For every line constraint, a non-anchor leaf member off the anchor's line by
    more than ``floor_m`` on the shared axis (vertical line -> x, horizontal line
    -> y) is nudged back onto it; a leaf on both a vertical and a horizontal line
    gets both axes. **Every** such off-line leaf is corrected -- line alignment is
    not budget-capped, because the point of asking for a line is that all of it
    lines up. Anchors, on-top uppers, and already-aligned leaves are never touched.
    Returns ``{object_id: [dx, dy]}`` in world metres, worst-first (the ordering is
    for readable logs/plans only -- nothing is dropped).
    """
    folder = Path(folder)
    dsl_path = _layout_opt_dir(folder) / OPTIMIZED_RELATIONAL_DSL_NAME
    constraints = json.loads(dsl_path.read_text(encoding="utf-8")).get("constraints") or []
    fp = executed_footprints(folder)
    uppers = _on_top_uppers(constraints)
    anchors = _constraint_anchors(constraints)

    def is_leaf(object_id: str) -> bool:
        return object_id in fp and object_id not in uppers and object_id not in anchors

    candidates: dict[str, list[float]] = {}
    for c in constraints:
        if not isinstance(c, dict) or c.get("type") not in (
            "in_same_horizontal_line",
            "in_same_vertical_line",
        ):
            continue
        axis = 1 if c["type"] == "in_same_horizontal_line" else 0  # horizontal shares y
        anchor = str(c.get("anchor", ""))
        if anchor not in fp:
            continue
        target = fp[anchor]["center_xy"][axis]
        for member in c.get("objects") or []:
            member = str(member)
            if member == anchor or not is_leaf(member):
                continue
            delta = target - fp[member]["center_xy"][axis]
            if abs(delta) > floor_m:
                candidates.setdefault(member, [0.0, 0.0])[axis] += float(delta)

    # Line alignment is budget-free: correct every off-line leaf. Sorting is
    # worst-first for readable logs/plans only -- nothing is dropped.
    ranked = sorted(candidates.items(), key=lambda kv: math.hypot(*kv[1]), reverse=True)
    return {object_id: nudge for object_id, nudge in ranked}


def compute_axis_rotations(folder: Path, *, floor_deg: float = ALIGN_CORRECT_FLOOR_DEG) -> dict[str, float]:
    """Corrective in-place yaw (deg) for every object whose ``align_axis`` (horizontal
    or vertical) long-axis orientation drifted more than ``floor_deg`` from target.

    ``align_axis`` targets an *undirected* world axis (horizontal = world x = 0 deg,
    vertical = world y = 90 deg): the object's min-area-box long edge is brought onto
    it by the minimal signed rotation in ``(-90, 90]``. Like line alignment this is
    budget-free -- every mis-oriented object is corrected. Skipped: on-top uppers
    (occluded / dictated by their base), on-top bases (rotating one would topple its
    stack), and ~round/square objects (box aspect ratio < ``MIN_AXIS_RATIO``, whose
    long axis is ill-defined). Returns ``{object_id: dyaw_deg}``.
    """
    folder = Path(folder)
    dsl_path = _layout_opt_dir(folder) / OPTIMIZED_RELATIONAL_DSL_NAME
    constraints = json.loads(dsl_path.read_text(encoding="utf-8")).get("constraints") or []
    fp = executed_footprints(folder)
    skip = _on_top_uppers(constraints) | _on_top_bases(constraints)

    out: dict[str, float] = {}
    for c in constraints:
        if not isinstance(c, dict) or c.get("type") != "align_axis":
            continue
        axis_name = str(c.get("axis", "")).lower()
        if axis_name not in ("horizontal", "vertical"):
            continue  # "any" imposes no target orientation
        obj = str(c.get("object"))
        if obj not in fp or obj in skip:
            continue
        if fp[obj].get("long_axis_ratio", 1.0) < MIN_AXIS_RATIO:
            continue  # ~round object -> orientation is meaningless, don't spin it
        target = 0.0 if axis_name == "horizontal" else 90.0
        dyaw = ((target - fp[obj]["long_axis_deg"] + 90.0) % 180.0) - 90.0
        if abs(dyaw) > floor_deg:
            out[obj] = float(dyaw)
    return out


def _convex_hull_2d(xy: np.ndarray) -> np.ndarray:
    """Convex-hull vertices of a 2D point set (or the points as-is if degenerate)."""
    from scipy.spatial import ConvexHull, QhullError

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 3:
        return xy
    try:
        return xy[ConvexHull(xy).vertices]
    except QhullError:
        return xy


def _convex_polys_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test: do two convex polygons (vertex arrays) overlap?"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or len(b) < 3:
        return False
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.hypot(axis[0], axis[1]))
            if norm < 1e-12:
                continue
            axis /= norm
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() - 1e-9 or pb.max() < pa.min() - 1e-9:
                return False  # found a separating axis -> disjoint
    return True


def _correction_would_collide(
    object_id: str, dx: float, dy: float, dyaw_deg: float, points: dict[str, np.ndarray]
) -> bool:
    """Would applying ``[dx, dy, dyaw]`` to ``object_id`` make its observed footprint
    newly overlap another object's -- judged purely from the perceived point clouds?

    The object's own points are rotated (about their centroid) and translated to the
    corrected pose; the corrected convex hull is tested against every other object's
    hull. Only a *newly introduced* overlap blocks the move -- objects already touching
    in the placement are not the correction's doing. No sim ground truth is consulted.
    """
    origin = points.get(object_id)
    if origin is None or len(origin) < 3:
        return False
    centroid = origin.mean(axis=0)
    theta = math.radians(dyaw_deg)
    rot = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64
    )
    moved = (origin - centroid) @ rot.T + centroid + np.array([dx, dy], dtype=np.float64)
    hull_moved = _convex_hull_2d(moved)
    hull_origin = _convex_hull_2d(origin)
    for other_id, other in points.items():
        if other_id == object_id or len(other) < 3:
            continue
        hull_other = _convex_hull_2d(other)
        if _convex_polys_overlap(hull_moved, hull_other) and not _convex_polys_overlap(
            hull_origin, hull_other
        ):
            return True
    return False


def plan_refine_nudges(folder: Path) -> dict[str, list[float]]:
    """Teleport ``refine_fn`` callback: run mid-simulation, right after Step P1 has
    placed the scene and captured its RGB-D + masks.

    Detects the placement's per-constraint deviation (saving ``deviation_before``),
    computes the budget-free alignment corrections -- line-position nudges AND
    align_axis yaw -- then drops any correction that would newly collide with another
    object (judged from the perceived point clouds only, never sim ground truth: if a
    move would cause a collision we do not do it). Records the plan and returns
    ``{pkl_key: [dx, dy, dyaw_deg]}`` (metres, metres, degrees) for the teleport's fix
    phase to re-place. Best-effort: on any failure it returns an empty dict so the
    placement result still stands.
    """
    folder = Path(folder)
    out_dir = _layout_feedback_dir(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    skipped: dict[str, list[float]] = {}
    try:
        before = detect_layout_deviation(folder)
        _write_json(out_dir / "deviation_before.json", before)
        translations = compute_leaf_nudges(folder)
        rotations = compute_axis_rotations(folder)
        points = executed_object_points(folder)
    except Exception as e:  # noqa: BLE001 -- refine planning must never break placement
        print(f"[layout_feedback] refine planning failed ({type(e).__name__}: {e})")
        translations, rotations, points = {}, {}, {}
    # Merge into one per-object correction: [dx, dy, dyaw_deg]. An object may need only
    # a translation (line), only a rotation (axis), or both.
    merged: dict[str, list[float]] = {}
    for object_id, (dx, dy) in translations.items():
        merged[object_id] = [float(dx), float(dy), 0.0]
    for object_id, dyaw in rotations.items():
        merged.setdefault(object_id, [0.0, 0.0, 0.0])[2] = float(dyaw)
    # Perceived-collision gate: keep only corrections that don't newly collide.
    nudges: dict[str, list[float]] = {}
    for object_id, (dx, dy, dyaw) in merged.items():
        if points and _correction_would_collide(object_id, dx, dy, dyaw, points):
            skipped[object_id] = [dx, dy, dyaw]
            print(
                f"[layout_feedback] skip {object_id} correction "
                f"(dx={dx * 1000:+.0f}mm dy={dy * 1000:+.0f}mm yaw={dyaw:+.0f}deg): "
                f"would collide (perceived)"
            )
        else:
            nudges[object_id] = [dx, dy, dyaw]
    _write_json(out_dir / "planned_nudges.json", {"nudges": nudges, "skipped_collision": skipped})
    return nudges


def finalize_feedback(folder: Path) -> dict[str, Any]:
    """After the Step-P1 refine teleport, re-perceive the (possibly fixed) result
    and write ``deviation_after`` + ``feedback_summary``.

    The executed RGB-D/mask capture now reflects the refined state when a fix ran,
    or the placement state when nothing was fixed; either way re-detecting gives the
    honest post-condition. Best-effort.
    """
    folder = Path(folder)
    out_dir = _layout_feedback_dir(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = _read_json(out_dir / "deviation_before.json")
    planned = _read_json(out_dir / "planned_nudges.json") or {}
    nudges = planned.get("nudges") or planned.get("nudges_m") or {}
    try:
        after = detect_layout_deviation(folder)
        _write_json(out_dir / "deviation_after.json", after)
    except Exception as e:  # noqa: BLE001
        print(f"[layout_feedback] after-detection failed ({type(e).__name__}: {e})")
        after = before
    summary = {
        "version": 2,
        "scene": folder.name,
        "nudges": nudges,  # {object_id: [dx_m, dy_m, dyaw_deg]}
        "n_objects_nudged": len(nudges),
        "n_flagged_before": (before or {}).get("n_flagged"),
        "n_flagged_after": (after or {}).get("n_flagged"),
    }
    _write_json(out_dir / "feedback_summary.json", summary)
    return summary


def _read_json(path: Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _axis_angle_gap_deg(long_axis_deg: float, target_deg: float) -> float:
    """Undirected angle gap (deg, [0, 90]) between an axis and a target direction."""
    d = abs(long_axis_deg - target_deg) % 180.0
    return min(d, 180.0 - d)


def detect_layout_deviation(
    folder: Path,
    *,
    line_tol_m: float = LINE_SPREAD_TOL_M,
    align_tol_deg: float = ALIGN_ANGLE_TOL_DEG,
    even_tol_m: float = EVEN_SPACE_TOL_M,
) -> dict[str, Any]:
    """Measure per-constraint completion deviation of the executed layout.

    Returns a report dict with a ``findings`` list (worst-first) and summary
    counts. ``on_top_of`` upper objects are dropped from every measurement.
    """
    folder = Path(folder)
    dsl_path = _layout_opt_dir(folder) / OPTIMIZED_RELATIONAL_DSL_NAME
    dsl = json.loads(dsl_path.read_text(encoding="utf-8"))
    constraints = dsl.get("constraints") or []
    fp = executed_footprints(folder)
    uppers = _on_top_uppers(constraints)

    def usable(object_id: str) -> bool:
        return object_id in fp and object_id not in uppers

    findings: list[dict[str, Any]] = []
    for c in constraints:
        if not isinstance(c, dict):
            continue
        ctype = c.get("type")

        if ctype in ("in_same_horizontal_line", "in_same_vertical_line"):
            axis = 1 if ctype == "in_same_horizontal_line" else 0  # horizontal shares y (axis 1)
            members = [o for o in (c.get("objects") or []) if usable(str(o))]
            if len(members) < 2:
                continue
            coords = [fp[str(o)]["center_xy"][axis] for o in members]
            deviation = float(max(coords) - min(coords))
            findings.append(
                {
                    "type": ctype,
                    "objects": members,
                    "metric": "axis_spread_m",
                    "deviation_m": deviation,
                    "flagged": deviation > line_tol_m,
                    "tol_m": line_tol_m,
                    "per_object": {str(o): round(fp[str(o)]["center_xy"][axis], 4) for o in members},
                }
            )

        elif ctype == "align_axis":
            obj = str(c.get("object"))
            axis_name = str(c.get("axis", "")).lower()
            if axis_name not in ("horizontal", "vertical") or not usable(obj):
                continue
            target = 0.0 if axis_name == "horizontal" else 90.0
            gap = _axis_angle_gap_deg(fp[obj]["long_axis_deg"], target)
            findings.append(
                {
                    "type": ctype,
                    "object": obj,
                    "axis": axis_name,
                    "metric": "angle_gap_deg",
                    "deviation_deg": gap,
                    "flagged": gap > align_tol_deg,
                    "tol_deg": align_tol_deg,
                }
            )

        elif ctype == "evenly_spaced_from_anchor":
            axis = 0 if str(c.get("axis", "x")).lower() == "x" else 1
            mode = str(c.get("mode", "footprint")).lower()
            order = [str(o) for o in (c.get("order") or c.get("objects") or [])]
            members = [o for o in order if usable(o)]
            if len(members) < 3:
                continue  # need >=3 to have >=2 gaps to compare
            members.sort(key=lambda o: fp[o]["center_xy"][axis])
            gaps = []
            for a, b in zip(members, members[1:]):
                if mode == "footprint":
                    gaps.append(fp[b]["min_xy"][axis] - fp[a]["max_xy"][axis])
                else:
                    gaps.append(fp[b]["center_xy"][axis] - fp[a]["center_xy"][axis])
            deviation = float(max(gaps) - min(gaps))
            findings.append(
                {
                    "type": ctype,
                    "objects": members,
                    "axis": c.get("axis"),
                    "mode": mode,
                    "metric": "gap_nonuniformity_m",
                    "deviation_m": deviation,
                    "flagged": deviation > even_tol_m,
                    "tol_m": even_tol_m,
                    "gaps_m": [round(g, 4) for g in gaps],
                }
            )

    def _mag(f: dict) -> float:
        return f.get("deviation_m", f.get("deviation_deg", 0.0))

    findings.sort(key=_mag, reverse=True)
    # Non-upper objects a constraint referenced but whose executed mask we could
    # not recover (occluded / empty): reported so a missing measurement is visible
    # rather than silently dropped.
    referenced: set[str] = set()
    for c in constraints:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "align_axis" and str(c.get("axis", "")).lower() in ("horizontal", "vertical"):
            referenced.add(str(c.get("object")))
        elif c.get("type") in (
            "in_same_horizontal_line",
            "in_same_vertical_line",
            "evenly_spaced_from_anchor",
        ):
            referenced.update(str(o) for o in (c.get("objects") or c.get("order") or []))
    missing = sorted(o for o in referenced if o not in uppers and o not in fp)
    return {
        "version": 1,
        "scene": folder.name,
        "n_constraints_measured": len(findings),
        "n_flagged": sum(1 for f in findings if f.get("flagged")),
        "excluded_on_top_uppers": sorted(uppers),
        "missing_footprints": missing,
        "findings": findings,
    }
