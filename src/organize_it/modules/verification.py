#!/usr/bin/env python3
"""Offline validity check for teleport runs -- no simulator required.

Given a scene folder that a teleport run recorded steps for (see
``organize_it.modules.teleport_steps``), this replays each recorded step and
checks that the object moved at that step had a **clear vertical lift path** in
the pre-move scene: you could pick it straight up and out without driving into
any other object. That is the same feasibility criterion the sgbot
``verify_teleport_steps.py`` uses, but computed directly from the real asset
meshes (sampled surface point clouds + a KD-tree overhang test) instead of a
physics engine -- so it runs anywhere ``trimesh`` + ``scipy`` are installed.

Per scene it reads ``steps/step_init.json`` .. ``steps/final.json`` and writes:

* ``RESULT_VERIFIED``            -- human-facing marker (only if every step ok)
* ``teleport_verification.json`` -- full machine-readable report (always)

The lift test (per step, on the PRE-move state)
-----------------------------------------------
The moving object's surface cloud is (conceptually) lifted straight up in +z, up
to ``margin`` above the tallest object in the scene. It is *blocked by* object O
iff O has surface material sitting in the object's lift column -- i.e. an O point
within ``COLLISION_THRESH_M`` horizontally of a moving point and between
``LIFT_STEP_M`` and the full lift height *above* it. Material merely beside the
object (same height) or below it never blocks, so honest neighbours don't cause
false rejects. A ``current_support`` override forgives the case where the only
blockers are objects the mover currently sits under that have not moved yet
(mirrors the sgbot verifier).

Usage
-----
    verify_teleport_steps.py <scene_dir>                 # one scene
    verify_teleport_steps.py <dataset_root> --batch      # every scene under it
    verify_teleport_steps.py <dataset_root> --batch --eval-subdir eval_no_goal_img_vlm_only

A "scene dir" is any directory containing a ``steps/`` subfolder next to the
teleport outputs. In ``--batch`` mode each immediate child is inspected (and,
with ``--eval-subdir``, that subfolder inside each child) for a ``steps/`` dir.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

# -- tunables (metres) --------------------------------------------------------
LIFT_STEP_M = 0.01  # material this far above the mover's top surface counts as "over" it
LIFT_MARGIN_M = 0.10  # lift until the object clears the tallest object by this much
FOOTPRINT_RES_M = 0.005  # xy grid cell used to rasterise the mover's footprint
FOOTPRINT_ERODE_CELLS = 1  # shrink the footprint by this many cells so a neighbour merely
# touching the mover's side is not counted as being "over" it
MIN_OVERLAP_PTS = 10  # this many other-object points in the lift column => "blocked"
SAMPLES_PER_OBJECT = 5000  # surface samples per object mesh (+ its vertices)
CANOPY_GAP_M = 0.04  # if a blocker's nearest lift-column material floats this far above the
# mover's top surface (clear air below it), it is an elevated overhead
# structure (lamp shade / monitor screen / laptop lid) rather than
# something resting on the mover, and is exempted -- the mover can be
# lifted out beneath it. Set with the user after reviewing the classes.

_CLOUD_CACHE: dict[tuple[str, tuple[float, float, float]], np.ndarray] = {}


# ===========================================================================
# geometry: rebuild each object's world-frame surface cloud from its asset mesh
# ===========================================================================
def _rpy_matrix(rpy: list[float]) -> np.ndarray:
    """URDF roll-pitch-yaw (fixed-axis XYZ) -> 3x3 rotation = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _urdf_link_frame_mesh(urdf_path: str):
    """Collision geometry of a (single-link) URDF, expressed in the link frame:
    each <collision><mesh> loaded, scaled by its own urdf mesh-scale and placed by
    its <origin>. SAPIEN's ``loader.scale`` (the asset scale) is applied on top by
    the caller. Returns a concatenated trimesh."""
    import xml.etree.ElementTree as ET

    import trimesh

    root = ET.parse(urdf_path).getroot()
    base = Path(urdf_path).parent
    parts = []
    for collision in root.iter("collision"):
        mesh_el = collision.find("geometry/mesh")
        if mesh_el is None:
            continue
        mesh = trimesh.load(base / mesh_el.get("filename"), force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        mscale = mesh_el.get("scale")
        if mscale:
            verts = verts * np.asarray([float(v) for v in mscale.split()], dtype=np.float64)
        origin = collision.find("origin")
        if origin is not None:
            rot = _rpy_matrix((origin.get("rpy") or "0 0 0").split())
            xyz = np.asarray([float(v) for v in (origin.get("xyz") or "0 0 0").split()], dtype=np.float64)
            verts = (rot @ verts.T).T + xyz
        parts.append(trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False))
    if not parts:
        raise ValueError(f"no collision mesh in {urdf_path}")
    return trimesh.util.concatenate(parts)


def _local_scaled_cloud(collision_mesh: str, scale: list[float]) -> np.ndarray:
    """Sample the asset's collision mesh once (surface + vertices) in its local
    frame and apply the per-axis (asset) scale, matching how SAPIEN built the body.
    Handles plain mesh files (.obj/.glb/.stl/...) and single-link .urdf assets."""
    key = (collision_mesh, (float(scale[0]), float(scale[1]), float(scale[2])))
    cached = _CLOUD_CACHE.get(key)
    if cached is not None:
        return cached

    import trimesh

    if collision_mesh.lower().endswith(".urdf"):
        mesh = _urdf_link_frame_mesh(collision_mesh)
    else:
        mesh = trimesh.load(collision_mesh, force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):  # force="mesh" usually collapses this, but be safe
            mesh = mesh.dump(concatenate=True)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    try:
        samples, _ = trimesh.sample.sample_surface(mesh, SAMPLES_PER_OBJECT)
        pts = np.vstack([np.asarray(samples, dtype=np.float64), verts])
    except Exception:
        pts = verts  # degenerate mesh (no area) -> vertices are all we have
    if pts.size == 0:
        raise ValueError(f"empty geometry for {collision_mesh}")
    pts = pts * np.asarray(scale, dtype=np.float64)  # asset scale (loader.scale), in local frame
    _CLOUD_CACHE[key] = pts
    return pts


def _world_cloud(obj: dict[str, Any]) -> np.ndarray:
    """World-frame surface cloud for a recorded object state."""
    local = _local_scaled_cloud(obj["collision_mesh"], obj["scale"])
    transform = np.asarray(obj["T_world"], dtype=np.float64).reshape(4, 4)
    return (transform[:3, :3] @ local.T).T + transform[:3, 3]


def _scene_clouds(state: dict[str, Any]) -> dict[str, np.ndarray]:
    return {cid: _world_cloud(obj) for cid, obj in state["objects"].items()}


# ===========================================================================
# the lift-clearance test
# ===========================================================================
class _Footprint:
    """The mover's xy footprint rasterised to a grid, with the top (max z) surface
    height per occupied cell. Used to test whether other objects sit in the mover's
    straight-up lift column."""

    def __init__(self, moving: np.ndarray):
        from scipy.ndimage import binary_erosion

        self.origin = moving[:, :2].min(axis=0)
        ij = np.floor((moving[:, :2] - self.origin) / FOOTPRINT_RES_M).astype(np.int64)
        self.nx = int(ij[:, 0].max()) + 1
        self.ny = int(ij[:, 1].max()) + 1
        flat = ij[:, 0] * self.ny + ij[:, 1]
        top = np.full(self.nx * self.ny, -np.inf)
        np.maximum.at(top, flat, moving[:, 2])  # tallest mover surface per cell
        self.top = top
        occ = np.isfinite(top).reshape(self.nx, self.ny)
        interior = binary_erosion(occ, iterations=FOOTPRINT_ERODE_CELLS)
        if not interior.any():  # thin object: erosion wiped it out
            interior = occ
        self.interior = interior.reshape(-1)

    def blocked_points(self, other: np.ndarray, max_lift: float) -> tuple[int, Optional[float]]:
        """Count `other` points that lie inside the footprint interior and above the
        mover's top surface there (by >= LIFT_STEP_M, within the lift reach) -- i.e.
        material the object would drive into on the way straight up. Also return the
        smallest such height above the mover's top (the gap to the nearest obstructing
        material), used to tell an elevated canopy from something resting on the mover."""
        ij = np.floor((other[:, :2] - self.origin) / FOOTPRINT_RES_M).astype(np.int64)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.nx) & (ij[:, 1] >= 0) & (ij[:, 1] < self.ny)
        if not inside.any():
            return 0, None
        idx = np.where(inside)[0]
        cell = ij[idx, 0] * self.ny + ij[idx, 1]
        keep = self.interior[cell]
        if not keep.any():
            return 0, None
        idx = idx[keep]
        cell = cell[keep]
        dz = other[idx, 2] - self.top[cell]  # height above the mover's top surface
        blocking = (dz >= LIFT_STEP_M) & (dz <= max_lift)
        n = int(np.count_nonzero(blocking))
        if n == 0:
            return 0, None
        return n, float(dz[blocking].min())


def verify_clear_lift(
    clouds: dict[str, np.ndarray],
    moving_cls: str,
    group_members: tuple[str, ...] = (),
) -> dict[str, Any]:
    if moving_cls not in clouds:
        raise KeyError(f"{moving_cls}: missing from pre-state objects")
    # A group move carries the base and its members up together as one rigid body,
    # so the lift column is tested against the UNION of their clouds and the members
    # (which legitimately rest on the base) are never counted as blockers.
    group = [moving_cls] + [m for m in group_members if m in clouds]
    exclude = set(group)
    moving = np.vstack([clouds[c] for c in group])
    scene_max_z = max(float(cloud[:, 2].max()) for cloud in clouds.values())
    moving_bottom = float(moving[:, 2].min())
    max_lift = max(LIFT_STEP_M, (scene_max_z + LIFT_MARGIN_M) - moving_bottom)
    footprint = _Footprint(moving)

    blockers: dict[str, int] = {}
    canopy_exempt: dict[str, dict[str, Any]] = {}
    for other_cls, other in clouds.items():
        if other_cls in exclude or other.size == 0:
            continue
        n, min_gap = footprint.blocked_points(other, max_lift)
        if n < MIN_OVERLAP_PTS:
            continue
        if min_gap is not None and min_gap >= CANOPY_GAP_M:
            # An elevated overhead structure (lamp/monitor/laptop): its material floats
            # >= CANOPY_GAP_M above the mover with clear air below, so the mover lifts
            # out beneath it. Recorded for transparency but not counted as a blocker.
            canopy_exempt[other_cls] = {"points": int(n), "gap_m": round(float(min_gap), 4)}
        else:
            blockers[other_cls] = int(n)

    result: dict[str, Any] = {"max_lift_m": max_lift}
    if canopy_exempt:
        result["canopy_exempt"] = canopy_exempt
    if blockers:
        result["ok"] = False
        result["blockers"] = blockers
    else:
        result["ok"] = True
        result["target_z"] = moving_bottom + max_lift
    return result


# ===========================================================================
# step files
# ===========================================================================
def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _step_index(path: Path) -> int:
    stem = path.stem
    if stem == "step_init" or not stem.startswith("step_"):
        raise ValueError(f"invalid step file name: {path}")
    return int(stem.split("_", 1)[1])


def _ordered_step_files(steps_dir: Path) -> list[Path]:
    files = sorted(
        (p for p in steps_dir.glob("step_*.json") if p.name != "step_init.json"),
        key=_step_index,
    )
    if not files:
        raise FileNotFoundError(f"no step_*.json files in {steps_dir}")
    actual = [_step_index(p) for p in files]
    expected = list(range(1, len(files) + 1))
    if actual != expected:
        raise ValueError(f"non-contiguous step files: expected={expected} actual={actual}")
    return files


def _load_current_support_graph(scene_dir: Path) -> dict[str, set[str]]:
    """`current_support_graph.json` is a list of [top, bottom] class-id pairs.
    Look for it next to steps/ (teleport writes it into the scene folder)."""
    for candidate in (
        scene_dir / "current_support_graph.json",
        scene_dir.parent / "current_support_graph.json",
    ):
        if candidate.is_file():
            graph: dict[str, set[str]] = {}
            for top, bottom in _load_json(candidate):
                graph.setdefault(str(top), set()).add(str(bottom))
            return graph
    return {}


def _support_override(
    moving_cls: str,
    lift_check: dict[str, Any],
    moved_before: set[str],
    current_support: dict[str, set[str]],
) -> Optional[dict[str, Any]]:
    """Forgive a block whose only blockers are objects the mover currently sits
    under (its current-support bottoms) that have not moved yet -- lifting the
    top off them is legitimate. Mirrors the sgbot verifier's override."""
    if lift_check["ok"]:
        return None
    blockers = set(lift_check.get("blockers", {}))
    bottoms = current_support.get(moving_cls, set())
    if not blockers or not bottoms or not blockers.issubset(bottoms):
        return None
    if bottoms & moved_before:
        return None
    return {
        "reason": "current_support_top_lift_override",
        "top_object": moving_cls,
        "support_bottoms": sorted(bottoms),
        "blocked_by": sorted(blockers),
    }


# ===========================================================================
# per-scene driver
# ===========================================================================
def verify_scene(scene_dir: Path) -> dict[str, Any]:
    scene_dir = scene_dir.expanduser().resolve()
    steps_dir = scene_dir / "steps"
    init_path = steps_dir / "step_init.json"
    final_path = steps_dir / "final.json"
    if not init_path.is_file():
        raise FileNotFoundError(f"missing {init_path}")
    if not final_path.is_file():
        raise FileNotFoundError(f"missing {final_path}")

    step_files = _ordered_step_files(steps_dir)
    states = {"step_init": _load_json(init_path)}
    for path in step_files:
        states[path.stem] = _load_json(path)
    current_support = _load_current_support_graph(steps_dir)

    checks: list[dict[str, Any]] = []
    pre_state = states["step_init"]
    pre_clouds = _scene_clouds(pre_state)
    moved_before: set[str] = set()
    for path in step_files:
        state = states[path.stem]
        action = state.get("action")
        if not action:
            raise ValueError(f"{path}: missing action")
        moving_cls = str(action["object_class"])
        members = (
            tuple(str(m) for m in action.get("member_classes", [])) if action.get("kind") == "group" else ()
        )
        lift_check = verify_clear_lift(pre_clouds, moving_cls, members)
        override = _support_override(moving_cls, lift_check, moved_before, current_support)
        check = {
            "step_index": state["step_index"],
            "step_file": path.name,
            "kind": action["kind"],
            "object_class": moving_cls,
            "object_name": action.get("object_name"),
            "ok": bool(lift_check["ok"] or override is not None),
            "lift_check": lift_check,
        }
        if members:
            check["group_members"] = list(members)
        if override is not None:
            check["support_override"] = override
        checks.append(check)
        # The whole group leaves its pre-move spot at once.
        moved_before.add(moving_cls)
        moved_before.update(members)
        pre_state = state
        pre_clouds = _scene_clouds(pre_state)

    final_state = _load_json(final_path)
    last_state = states[step_files[-1].stem]
    final_matches_last = final_state["objects"].keys() == last_state["objects"].keys()
    return {
        "schema_version": 1,
        "scene_dir": str(scene_dir),
        "scene_id": states["step_init"].get("scene_id"),
        "n_steps": len(step_files),
        "ok": all(c["ok"] for c in checks) and final_matches_last,
        "final_matches_last_step": final_matches_last,
        "checks": checks,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_outputs(scene_dir: Path, report: dict[str, Any], write_marker: bool) -> None:
    (scene_dir / "teleport_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    marker = scene_dir / "RESULT_VERIFIED"
    if not write_marker:
        return
    if not report["ok"]:
        if marker.exists():
            marker.unlink()
        return
    lines = ["ok: true", f"time: {datetime.now(timezone.utc).isoformat()}"]
    video = scene_dir / "teleport.mp4"
    if video.is_file():
        lines.append(f"video_hash: {_sha256_file(video)}")
    canopy = [c for c in report["checks"] if c["lift_check"].get("canopy_exempt")]
    for c in canopy:
        ex = c["lift_check"]["canopy_exempt"]
        detail = ",".join(f"{k}({v['gap_m'] * 100:.0f}cm)" for k, v in ex.items())
        lines.append(
            f"reverify: overhead_canopy_exempt step={c['step_index']} "
            f"object={c['object_class']} above={detail}"
        )
    overrides = [c for c in report["checks"] if c.get("support_override")]
    for c in overrides:
        lines.append(
            "reverify: current_support_lift_override "
            f"step={c['step_index']} object={c['object_class']} "
            f"blocked_by={','.join(c['support_override']['blocked_by'])}"
        )
    marker.write_text("\n".join(lines) + "\n", encoding="utf-8")
