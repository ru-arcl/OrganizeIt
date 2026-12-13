"""SE2/SE3 transform classification for the Step F assignment pair.

Runs as Step after_F in the main DAG. It feeds the Step F before/after
assignment debug image (``current_goal_assignment_debug.png``) to ``vlm.codex``,
resolves the numeric-label verdicts onto our English object ids via
``reference_mask_assignment.json``, and stores the resolved per-object SE2/SE3
classification as ``se3_detection.json`` inside the same
``step_F_reference_assignment`` folder. Step I (render_pose_fix) reads the
resolved modes to decide each object's pose-candidate set.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from organize_it.modules.pure_vlm_mask_assignment import DEBUG_PAIR_NAME

from organize_it.modules.vlm import codex

from .artifacts import REFERENCE_ASSIGNMENT_NAME, _reference_assignment_dir, _write_json

SE3_DETECTION_NAME = "se3_detection.json"

# Objects with no SE2/SE3 label recovered from the VLM classification fall back
# to SE3 -- the conservative choice, since SE3 keeps the full pose-candidate set
# (a mislabelled SE2 would wrongly prune away valid tilted poses).
DEFAULT_MODE = "SE3"

SE3_DETECTION_PROMPT = (
    "You are given a before-and-after image pair of the same tabletop scene. "
    "Objects are marked with matching labels across the two images. A label is either a "
    "plain number (e.g. 3) marking a single object, or a number followed by a letter "
    "(e.g. 1A, 1B) used when several distinct physical items in the LEFT image all "
    "correspond to the SAME single labeled region (label 1) in the right image. Each "
    "lettered label (1A, 1B, ...) is a SEPARATE physical object and MUST be classified "
    "on its own. Classify each label's transformation from the left image to the right "
    "image as either SE2 or SE3. Definitions: - SE2: The object only changes tabletop "
    "translation and yaw, including possible height changes caused by stacking or support "
    "changes. The object keeps the same gravity-consistent orientation. - SE3: The object "
    "undergoes a true 3D pose change, such as tilting, rolling, pitching, flipping, lying "
    "down, standing up, being inserted into a container, leaning against another object, "
    "or changing support mode. The left image is a real photographic capture of a STABLE, "
    "current tabletop scene: every object in it is at rest in a gravity-stable pose. The "
    "right image is its organization/target result. Use the table as the plane anchor to "
    "decide whether an SE3 change actually happened or not. Note that the camera view is "
    "not necessarily level or top-down: the camera may be tilted, so an object that looks "
    "tilted in the image may not actually be tilted relative to the table plane. Because "
    "the left scene is physically stable, an object that appears tilted there is almost "
    "certainly just standing upright under a tilted camera, not truly leaning. "
    "Important: - The right image may contain hallucinated "
    "appearance or shape changes. - Do not classify an object as SE3 only because its "
    "texture, color, label, category detail, handle, or visual appearance changed. - If "
    "the physical pose is still upright/on-table and only position/yaw changed, classify "
    "it as SE2. - When several lettered labels share a base number (1A, 1B, ...), judge "
    "each lettered item independently against that same right-image region; they can "
    "receive different verdicts. - Only SE3 objects require reasons. - SE2 "
    "objects must not have reasons. - Every label must appear exactly once, "
    'either in "SE2" or in "SE3", written exactly as drawn (keep any letter suffix). '
    "Return only valid JSON. Do not include markdown, "
    "comments, explanations, or extra text. Use exactly this schema: "
    '{ "SE2": ["label"], "SE3": [ { "id": "label", "reason": "brief reason" } ] }'
)


def debug_image_path(folder: str | Path) -> Path:
    """Path to the Step F before/after assignment debug image."""
    return _reference_assignment_dir(Path(folder)) / DEBUG_PAIR_NAME


def output_path(folder: str | Path) -> Path:
    """Path where the SE2/SE3 classification JSON is written."""
    return _reference_assignment_dir(Path(folder)) / SE3_DETECTION_NAME


def parse_se3_response(response: str) -> dict[str, Any] | None:
    """Parse the VLM response into a dict, tolerating markdown fences / stray text."""
    text = str(response).strip()
    if not text:
        return None
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced is not None:
        candidates.insert(0, fenced.group(1).strip())
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _norm_label(value: Any) -> str | None:
    """Normalize a display label to ``<int><SUFFIX>`` form (``" 1a " -> "1A"``).

    Handles both plain numeric goal-display labels (``"1"``) and the letter-suffixed
    per-object labels (``"1A"``) drawn on the current side of the debug image when
    several objects collapse onto one goal region. Returns ``None`` if the value is
    not a recognizable label.
    """
    text = str(value).strip().upper()
    match = re.fullmatch(r"(\d+)([A-Z]*)", text)
    if match is None:
        return None
    return f"{int(match.group(1))}{match.group(2)}"


def _label_modes_from_raw(raw: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Map each display label to its VLM-assigned mode + reason.

    The VLM classifies by the labels drawn in the assignment debug image, i.e. the
    ``se3_display_label`` values (``goal_display_mask_id`` optionally suffixed with a
    letter). SE2 entries are plain labels; SE3 entries are ``{"id": label,
    "reason": str}`` objects.
    """
    modes: dict[str, dict[str, str]] = {}
    for entry in raw.get("SE2") or []:
        label = _norm_label(entry)
        if label is None:
            continue
        modes[label] = {"mode": "SE2", "reason": ""}
    for entry in raw.get("SE3") or []:
        if isinstance(entry, dict):
            label_val = entry.get("id")
            reason = str(entry.get("reason", "") or "")
        else:
            label_val = entry
            reason = ""
        label = _norm_label(label_val)
        if label is None:
            continue
        modes[label] = {"mode": "SE3", "reason": reason}
    return modes


def build_objects_result(raw: dict[str, Any], assignments: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Resolve the per-numeric-label VLM verdict onto our English object ids.

    ``assignments`` is ``reference_mask_assignment.json['assignments']``: each
    English object id carries the ``se3_display_label`` it was drawn with (falling
    back to ``goal_display_mask_id`` for legacy artifacts). An object whose label
    was not returned by the VLM (missing) falls back to :data:`DEFAULT_MODE` (SE3).
    """
    label_modes = _label_modes_from_raw(raw)
    objects_result: dict[str, dict[str, str]] = {}
    for object_id, info in assignments.items():
        display_label = None
        if isinstance(info, dict):
            display_label = info.get("se3_display_label") or info.get("goal_display_mask_id")
        label = _norm_label(display_label) if display_label is not None else None
        verdict = label_modes.get(label) if label is not None else None
        if verdict is None:
            objects_result[str(object_id)] = {
                "mode": DEFAULT_MODE,
                "source": "fallback",
                "reason": "",
            }
        else:
            objects_result[str(object_id)] = {
                "mode": verdict["mode"],
                "source": "vlm",
                "reason": verdict["reason"],
            }
    return objects_result


def _load_assignments(folder: Path) -> dict[str, Any]:
    path = _reference_assignment_dir(folder) / REFERENCE_ASSIGNMENT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"reference mask assignment not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    assignments = data.get("assignments")
    if not isinstance(assignments, dict):
        raise ValueError(f"{path} is missing an 'assignments' mapping")
    return assignments


def detect_se3(
    folder: str | Path,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Classify each object's Step F current->goal transform as SE2 or SE3.

    Reads the assignment debug image from the step_F folder, queries the VLM,
    resolves the numeric-label verdicts onto our English object ids via
    ``reference_mask_assignment.json``, and writes the resolved classification to
    ``se3_detection.json``. The written schema is::

        {
          "objects_result": {
            "<object_id>": {"mode": "SE2"|"SE3", "source": "vlm"|"fallback", "reason": str}
          },
          "raw": <original VLM json>
        }

    so downstream (render_pose_fix) can read per-object modes directly without
    re-parsing the numeric labels.
    """
    folder = Path(folder)
    debug_image = debug_image_path(folder)
    if not debug_image.is_file():
        raise FileNotFoundError(f"assignment debug image not found: {debug_image}")

    codex_kwargs: dict[str, Any] = {}
    if model is not None:
        codex_kwargs["model"] = model
    if reasoning_effort is not None:
        codex_kwargs["reasoning_effort"] = reasoning_effort

    response = codex(SE3_DETECTION_PROMPT, images=[str(debug_image)], **codex_kwargs)
    raw = parse_se3_response(response)
    if raw is None or "SE2" not in raw or "SE3" not in raw:
        raise RuntimeError(f"VLM response was not valid SE2/SE3 JSON:\n{response}")

    assignments = _load_assignments(folder)
    objects_result = build_objects_result(raw, assignments)

    payload = {"objects_result": objects_result, "raw": raw}
    _write_json(output_path(folder), payload)
    return payload
