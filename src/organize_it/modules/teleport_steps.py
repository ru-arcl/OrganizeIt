#!/usr/bin/env python3
"""
teleport_steps -- record the teleport plan's intermediate states so the result
can be *offline* verified later (without re-running the SAPIEN simulator).

For every stage of a teleport run we dump one JSON file into
``<scene_dir>/steps/``::

    step_init.json   -- the messy scene as loaded (before any move)
    step_1.json      -- full scene state right after executing plan step 1
    ...
    step_N.json      -- ... after plan step N
    final.json       -- final settled state (mirrors the last step)

Each file records EVERY object's pose (as ``pos`` + quaternion + a 4x4 world
matrix), its tight world AABB, and a reference to the real collision mesh
(``collision_mesh`` + ``scale``) so a checker can rebuild the exact geometry
from the assets on disk -- no simulator, no asset library needed offline. The
companion checker is ``scripts/verify_teleport_steps.py``.

Objects are keyed by their pkl / DSL id (e.g. ``"bread"``, ``"plate"``) -- the
same ids used by ``current_support_graph.json`` and the dependency plan, so the
checker's ``current_support`` override lines up with the recorded actions. This
mirrors the sgbot ``verify_teleport_steps.py`` "class"-keyed step schema.

The recorder holds live SAPIEN entity handles but imports SAPIEN lazily (inside
methods), so importing this module stays cheap and side-effect free.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = 1
STEPS_DIRNAME = "steps"


class StepRecorder:
    """Accumulates per-step scene snapshots and writes them under ``out_dir``.

    Usage::

        rec = StepRecorder(ts, scene_dir / "steps", scene_id, frame)
        for cid, meta in ...:
            rec.register(cid, name=..., entity=..., asset=...)
        rec.record_init()
        ... execute step ...
        rec.record_step("goal", moved_cid)
        ... more steps ...
        rec.record_final()
    """

    def __init__(self, ts: Any, out_dir: Path, scene_id: str, frame: dict[str, Any]):
        self.ts = ts
        self.out_dir = Path(out_dir)
        self.scene_id = str(scene_id)
        self.frame = frame
        self._objs: dict[str, dict[str, Any]] = {}  # class_id -> meta (+ entity)
        self._step = 0
        self._prepared = False

    # -- registration -------------------------------------------------------
    def register(
        self,
        class_id: str,
        *,
        name: str,
        label: Optional[str],
        asset_id: Optional[str],
        scale: Any,
        collision_mesh: Any,
        visual_mesh: Any,
        entity: Any,
    ) -> None:
        self._objs[str(class_id)] = {
            "name": str(name),
            "label": None if label is None else str(label),
            "asset_id": None if asset_id is None else str(asset_id),
            "scale": [float(s) for s in scale],
            "collision_mesh": str(collision_mesh),
            "visual_mesh": str(visual_mesh),
            "entity": entity,
        }

    # -- snapshot writers ---------------------------------------------------
    def record_init(self) -> None:
        self._step = 0
        self._write("step_init.json", "init", None)

    def record_step(self, kind: str, moved_class: str, *, in_holder: Optional[str] = None) -> None:
        moved_class = str(moved_class)
        if moved_class not in self._objs:
            raise KeyError(f"record_step: unknown class id {moved_class!r}")
        self._step += 1
        action = {
            "kind": str(kind),
            "object_class": moved_class,
            "object_name": self._objs[moved_class]["name"],
            "in_holder": None if in_holder is None else str(in_holder),
        }
        self._write(f"step_{self._step}.json", "step", action)

    def record_group_step(
        self,
        base_class: str,
        member_classes: list[str],
        *,
        sub_kind: str = "goal",
    ) -> None:
        """Record a rigid group move: the base and every listed member travel by
        one shared delta at once. The full scene state is captured as usual; the
        action names the whole moved set so the verifier checks the union's joint
        lift clearance and treats the intra-stack contacts as legitimate."""
        base_class = str(base_class)
        if base_class not in self._objs:
            raise KeyError(f"record_group_step: unknown class id {base_class!r}")
        members = [str(m) for m in member_classes if str(m) in self._objs]
        self._step += 1
        action = {
            "kind": "group",
            "sub_kind": str(sub_kind),
            "object_class": base_class,
            "object_name": self._objs[base_class]["name"],
            "member_classes": members,
            "member_names": [self._objs[m]["name"] for m in members],
            "in_holder": None,
        }
        self._write(f"step_{self._step}.json", "step", action)

    def record_final(self) -> None:
        self._write("final.json", "final", None)

    # -- internals ----------------------------------------------------------
    def _prepare(self) -> None:
        if self._prepared:
            return
        if self.out_dir.exists():
            shutil.rmtree(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._prepared = True

    def _aabb(self, entity: Any) -> tuple[Optional[list[float]], Optional[list[float]]]:
        import sapien.core as sapien

        render_body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if render_body is None:
            return None, None
        box = np.asarray(render_body.compute_global_aabb_tight(), dtype=np.float64)
        return box[0].tolist(), box[1].tolist()

    def _object_states(self) -> dict[str, Any]:
        self.ts.scene.update_render()
        out: dict[str, Any] = {}
        for cid, meta in self._objs.items():
            entity = meta["entity"]
            pose = entity.get_pose()
            transform = np.asarray(pose.to_transformation_matrix(), dtype=np.float64)
            q_wxyz = [float(v) for v in pose.q]  # SAPIEN native = wxyz
            amin, amax = self._aabb(entity)
            out[cid] = {
                "class": cid,
                "name": meta["name"],
                "label": meta["label"],
                "asset_id": meta["asset_id"],
                "scale": meta["scale"],
                "collision_mesh": meta["collision_mesh"],
                "visual_mesh": meta["visual_mesh"],
                "pos": [float(v) for v in pose.p],
                "quat_wxyz": q_wxyz,
                "quat_xyzw": [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]],
                "T_world": transform.tolist(),
                "aabb_min": amin,
                "aabb_max": amax,
            }
        return out

    def _write(self, filename: str, phase: str, action: Optional[dict[str, Any]]) -> None:
        self._prepare()
        doc = {
            "schema_version": SCHEMA_VERSION,
            "scene_id": self.scene_id,
            "phase": phase,
            "step_index": self._step,
            "action": action,
            "frame": self.frame,
            "objects": self._object_states(),
        }
        (self.out_dir / filename).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
