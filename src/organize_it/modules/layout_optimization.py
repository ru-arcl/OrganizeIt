"""XY layout optimization for Step 6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# Stop tracing once this fraction of the source edge interval has been occluded.


TABLETOP_AREA_FILE = "tabletop_area.json"
SCENE_JSON_FILE = "scene.json"


def _normalize_workspace_bounds(bounds: dict[str, float]) -> dict[str, float]:
    out = {
        "x_min": float(bounds["x_min"]),
        "x_max": float(bounds["x_max"]),
        "y_min": float(bounds["y_min"]),
        "y_max": float(bounds["y_max"]),
    }
    if not (out["x_min"] < out["x_max"] and out["y_min"] < out["y_max"]):
        raise ValueError(f"Invalid workspace bounds: {out}")
    return out


def _tabletop_area_from_scene_json(folder: Path, path: Path) -> dict[str, Any] | None:
    scene_path = folder / SCENE_JSON_FILE
    if not scene_path.is_file():
        return None

    scene_payload = json.loads(scene_path.read_text(encoding="utf-8"))
    if not isinstance(scene_payload, dict):
        raise ValueError(f"{scene_path} must contain a JSON object")
    generation = scene_payload.get("generation")
    if not isinstance(generation, dict) or "workspace_bounds_ur_base" not in generation:
        return None

    raw_bounds = np.asarray(generation["workspace_bounds_ur_base"], dtype=np.float64).reshape(-1)
    if raw_bounds.size < 4:
        raise ValueError(f"{scene_path}: generation.workspace_bounds_ur_base must contain at least 4 numbers")
    x0, x1, y0, y1 = [float(v) for v in raw_bounds[:4]]
    x_min, x_max = sorted((x0, x1))
    y_min, y_max = sorted((y0, y1))
    payload = {
        "frame": "table/world frame: generated from scene.json generation.workspace_bounds_ur_base",
        "min": [x_min, y_min, 0.0],
        "max": [x_max, y_max, 0.0],
        "size": [x_max - x_min, y_max - y_min],
        "source": str(scene_path),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_or_create_tabletop_area(folder: Path) -> tuple[Path, dict[str, Any]]:
    path = folder / TABLETOP_AREA_FILE
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = _tabletop_area_from_scene_json(folder, path)
        if payload is None:
            scene_path = folder / SCENE_JSON_FILE
            raise FileNotFoundError(
                f"缺少 {path}。请在数据文件夹中添加 tabletop_area.json；或提供包含 "
                f"generation.workspace_bounds_ur_base 的 {scene_path} 后再运行 Step 6 layout optimization。"
            )

    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return path, payload


def load_tabletop_workspace_bounds(folder: str | Path) -> dict[str, float]:
    folder_path = Path(folder).expanduser().resolve()
    path, payload = _load_or_create_tabletop_area(folder_path)
    low = np.asarray(payload.get("min"), dtype=np.float64).reshape(-1)
    high = np.asarray(payload.get("max"), dtype=np.float64).reshape(-1)
    if low.size < 2 or high.size < 2:
        raise ValueError(f"{path} must contain min/max arrays with at least x,y")
    return _normalize_workspace_bounds(
        {
            "x_min": float(low[0]),
            "x_max": float(high[0]),
            "y_min": float(low[1]),
            "y_max": float(high[1]),
        }
    )
