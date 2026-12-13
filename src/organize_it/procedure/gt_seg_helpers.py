"""Shared helpers for the GT-segmentation pipeline path.

Used by:
  - :mod:`organize_it.procedure.step0_prepare_gt_view`
  - :mod:`organize_it.procedure.step1_get_goal_from_gt_view`
  - :mod:`organize_it.procedure.step2_current_perception_gtseg`

The GT-seg path replaces SAM3-based current perception with the
ground-truth ``current_pybullet_segmentation.npy`` produced by
``collect_dataset.py`` -- handy for benchmark runs where the real-world
perception step is not the variable being studied.

Originally lived inside
``experiments/main_sgbot_compare/run_gtseg_pipeline.py`` (a script-level
prototype). Promoted to a reusable canonical module so the
``streamline_procedures`` scheduler can drive it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np


# --- Filenames the GT-seg path stamps into the scene folder --------------


# --- Small JSON / image utilities ----------------------------------------
def read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON object: {path}")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize_object_id(label: str) -> str:
    """Turn a free-text semantic label into an object_id slug usable as a Python id."""
    obj_id = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower())
    obj_id = re.sub(r"_+", "_", obj_id).strip("_")
    if not obj_id:
        raise ValueError(f"Cannot build object id from label: {label!r}")
    return obj_id


# --- Instance filtering / metadata parsing --------------------------------
def is_excluded_gt_instance(item: dict[str, Any]) -> bool:
    """Skip table / ground / arm / support meshes -- the pipeline only wants tabletop objects."""
    cls = str(item.get("class") or "").strip().lower()
    name = str(item.get("name") or "").strip().lower()
    if cls in {"ground", "support_table", "table"}:
        return True
    if name in {"ground_plane", "plane"}:
        return True
    return "support" in name


def instance_label(item: dict[str, Any]) -> str:
    cls = str(item.get("class") or "").strip()
    if cls and cls.lower() not in {"ground", "support_table"}:
        return cls
    name = str(item.get("name") or "").strip()
    if name:
        return name
    raise ValueError(f"Cannot infer semantic label from instance metadata: {item}")


def gt_instances(folder: Path, seg: np.ndarray) -> list[dict[str, Any]]:
    """Build the canonical per-instance list consumed by Step 0/2.

    Reads ``extract_meta.json`` for the instance-id -> semantic-class mapping
    and the segmentation array for per-instance pixel area. Duplicate
    semantic labels get suffixed (``knife``, ``knife_2``, ...).
    """
    meta = read_json(Path(folder) / "extract_meta.json")
    instances = meta.get("segmentation", {}).get("instances")
    if not isinstance(instances, dict):
        raise ValueError("extract_meta.json missing segmentation.instances")

    rows: list[dict[str, Any]] = []
    for raw_id, item in sorted(instances.items(), key=lambda kv: int(kv[0])):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid instance metadata for id={raw_id}: {item!r}")
        instance_id = int(raw_id)
        if instance_id <= 0 or is_excluded_gt_instance(item):
            continue
        mask = seg == instance_id
        area = int(mask.sum())
        if area <= 0:
            continue
        label = instance_label(item)
        rows.append(
            {
                "instance_id": instance_id,
                "semantic_label": label,
                "base_object_id": normalize_object_id(label),
                "pixel_area": area,
                "metadata": item,
            }
        )

    if not rows:
        raise RuntimeError("No non-table GT instances found in current_pybullet_segmentation.npy")

    # Disambiguate duplicates: ``knife`` -> ``knife_1`` / ``knife_2`` when N>=2.
    counts: dict[str, int] = {}
    for row in rows:
        base = str(row["base_object_id"])
        counts[base] = counts.get(base, 0) + 1
    seen: dict[str, int] = {}
    for row in rows:
        base = str(row["base_object_id"])
        seen[base] = seen.get(base, 0) + 1
        row["object_id"] = base if counts[base] == 1 else f"{base}_{seen[base]}"
    return rows


# --- GT-segmentation visualization (for VLM input + debug) ---------------
