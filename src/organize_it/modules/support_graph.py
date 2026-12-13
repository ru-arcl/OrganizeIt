from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable, List, Tuple

from .vlm import codex


SUPPORTING_PROMPT = """You are given an image of a tabletop scene with object labels.

The scene contains exactly these objects -- use these EXACT ids and nothing else:
{object_list}

Extract only direct physical support relations between objects.

A support relation exists only when one object is physically placed on top of another object, and the lower object supports the upper object.

Output format:
[
    (<upper_item>, <supporting_item>),
    ...
]

Rules:
1. Use ONLY the exact object ids listed above, copied verbatim -- same spelling,
   same underscores, same case. Do NOT transcribe labels off the image and do
   NOT invent names; every id you output must be one of the ids listed above.
2. Only output object-to-object support relations.
3. Do NOT include objects that are directly supported by the table.
4. Do NOT include the table as a supporting item.
5. Output only the direct supporting object, not indirect supports.
   For example, if cup is on plate and plate is on table, output only ("cup", "plate").
6. If an object merely touches another object but is not vertically supported by it, do not output that relation.
7. Return a valid Python list of tuples.
8. Do not output any explanation or extra text."""


def _extract_list_block(text: str) -> str:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.replace("```python", "").replace("```json", "").replace("```", "").strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("response does not contain a Python list")
    return text[start : end + 1]


def parse_support_graph_response(text: str) -> List[Tuple[str, str]]:
    obj = ast.literal_eval(_extract_list_block(text))
    if not isinstance(obj, list):
        raise ValueError("support graph response must be a list")

    edges: List[Tuple[str, str]] = []
    for item in obj:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f"support graph item must be a 2-tuple: {item!r}")
        upper, lower = item
        if not isinstance(upper, str) or not isinstance(lower, str):
            raise ValueError(f"support graph tuple entries must be strings: {item!r}")
        upper = upper.strip()
        lower = lower.strip()
        if not upper or not lower:
            raise ValueError(f"support graph tuple entries must be non-empty: {item!r}")
        edges.append((upper, lower))
    return edges


def _normalize_id(text: str) -> str:
    """Loose key for matching a VLM label to a canonical object id."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _resolve_edges(
    edges: List[Tuple[str, str]], object_ids: List[str]
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Map VLM edge ids onto the canonical scene object ids.

    Tolerates underscore / space / case slips. Returns (resolved_edges,
    unresolved_labels); an edge with an unresolvable endpoint is left out.
    """
    norm_to_canonical = {_normalize_id(o): o for o in object_ids}
    resolved: List[Tuple[str, str]] = []
    unresolved: List[str] = []
    for upper, lower in edges:
        u = norm_to_canonical.get(_normalize_id(upper))
        l = norm_to_canonical.get(_normalize_id(lower))
        if u is None:
            unresolved.append(upper)
        if l is None:
            unresolved.append(lower)
        if u is not None and l is not None:
            resolved.append((u, l))
    return resolved, unresolved


def _write_support_graph(out_path: Path, edges: List[Tuple[str, str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(edges, ensure_ascii=False, indent=2), encoding="utf-8")


def build_support_graph(
    goal_segmentation_path: Path,
    out_path: Path,
    object_ids: Iterable[str],
) -> List[Tuple[str, str]]:
    """Ask the VLM for object support relations, constrained to `object_ids`.

    The exact scene object ids are given to the VLM in the prompt so it does not
    have to read labels off the image. The response is still resolved against
    `object_ids` (tolerating underscore/space/case slips); the written
    support_graph.json always uses canonical ids. If after 3 attempts some ids
    stay unresolvable, the offending edges are dropped rather than failing the
    scene.
    """
    if not goal_segmentation_path.exists():
        raise FileNotFoundError(f"Missing goal segmentation image: {goal_segmentation_path}")
    object_ids = [str(o) for o in object_ids]
    if not object_ids:
        raise ValueError("build_support_graph requires a non-empty object_ids list")

    prompt = SUPPORTING_PROMPT.format(object_list="\n".join(f"- {o}" for o in object_ids))

    last_error: Exception | None = None
    best_resolved: List[Tuple[str, str]] | None = None
    for _ in range(3):
        response = codex(prompt, str(goal_segmentation_path))
        try:
            edges = parse_support_graph_response(response)
        except Exception as exc:
            last_error = exc
            continue

        resolved, unresolved = _resolve_edges(edges, object_ids)
        if not unresolved:
            _write_support_graph(out_path, resolved)
            return resolved

        last_error = ValueError(f"VLM produced unknown object ids: {sorted(set(unresolved))}")
        if best_resolved is None or len(resolved) > len(best_resolved):
            best_resolved = resolved

    if best_resolved is not None:
        print(
            "[support_graph] WARNING: after 3 attempts some ids stayed unresolved "
            f"({last_error}); keeping {len(best_resolved)} resolved edge(s)."
        )
        _write_support_graph(out_path, best_resolved)
        return best_resolved

    raise RuntimeError(f"Failed to parse support graph from VLM after 3 attempts: {last_error}")


def _load_cached_edges(path: Path) -> List[Tuple[str, str]] | None:
    """Read a previously-written support_graph.json back into edge tuples.

    Returns None if the file is absent or unparseable (caller falls back to a
    fresh VLM query).
    """
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    edges: List[Tuple[str, str]] = []
    for item in raw or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            edges.append((str(item[0]), str(item[1])))
    return edges


def build_current_support_graph(
    scene: Any,
    folder: Path,
    *,
    image_name: str = "current_segmentation_colorful.png",
    graph_name: str = "current_support_graph.json",
    force: bool = False,
) -> List[Tuple[str, str]]:
    """Build the INITIAL (current) support graph and tag off-table objects.

    Renders a VLM-friendly colored mask overlay of the *current* scene
    (``scene.rgb`` + each object's ``mask``), asks the VLM which objects sit on
    top of another object (i.e. are NOT directly on the table), writes
    ``folder/graph_name`` + ``folder/image_name``, and sets
    ``obj.starts_off_table`` on every object accordingly.

    Cache: if ``folder/graph_name`` already exists and ``force`` is False, the
    cached edges are reused and the VLM is NOT queried again (the overlay image
    is left untouched).

    Returns the list of (upper, lower) edges.
    """
    folder = Path(folder)
    graph_path = folder / graph_name

    from .object_id_utils import is_table_object_id

    items: dict[str, dict[str, Any]] = {}
    object_ids: List[str] = []
    for obj_id_raw, obj in scene.objects.items():
        obj_id = str(obj_id_raw)
        if is_table_object_id(obj_id) or getattr(obj, "mask", None) is None:
            continue
        items[obj_id] = {"mask": obj.mask}
        object_ids.append(obj_id)

    edges: List[Tuple[str, str]] | None = None
    if not force:
        edges = _load_cached_edges(graph_path)
        if edges is not None:
            print(
                f"[support_graph] current: using cached {graph_path.name} "
                f"({len(edges)} edge(s)); skipping VLM."
            )

    if edges is None:
        if not object_ids or getattr(scene, "rgb", None) is None:
            edges = []
            _write_support_graph(graph_path, edges)
        else:
            from .sam3 import _save_segmentation_visualization

            image_path = folder / image_name
            _save_segmentation_visualization(scene.rgb, items, str(image_path))
            edges = build_support_graph(image_path, graph_path, object_ids)

    off_table = {upper for upper, _ in edges}
    for obj_id_raw, obj in scene.objects.items():
        obj.starts_off_table = str(obj_id_raw) in off_table

    return edges
