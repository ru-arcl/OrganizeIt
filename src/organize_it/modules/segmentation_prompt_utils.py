from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from PIL import Image

from .vlm import codex


DEFAULT_BANNED_PROMPT_WORDS = {
    "object",
    "item",
    "thing",
    "stuff",
    "container",
    "tool",
    "table",
    "desk",
    "tabletop",
    "background",
    "shadow",
    "reflection",
    "robot",
    "gripper",
    "camera",
    "hand",
    "arm",
}

SEGMENTATION_PROMPT_EXPANSION_TEMPLATE = """Look at this tabletop {view_name} image and propose English segmentation prompts that are likely to help a segmentation model detect the visible tabletop objects.

Requirements:
- Focus only on movable tabletop objects visible in the image.
- Do NOT include table, desk, tabletop, background, shadow, reflection, robot arm, gripper, hand, or camera.
- Output short English noun phrases that could be used directly as segmentation prompts.
- Include multiple useful variants when appropriate, such as synonyms or slightly more specific names.
- For a rigid electronic device with an attached cable, name the rigid device
  itself (for example "USB-C hub", "docking station", or "multiport adapter").
  Do not describe the whole device as merely a cable.
- Prompts must be 1 to 3 words each.
- Avoid generic prompts like "object", "item", "thing", "stuff", "container", "tool".
- Return JSON only.
- Return a JSON array of strings.
- Keep the total list concise, at most {max_prompts} prompts.
"""


def mask_out_regions(
    rgb: np.ndarray,
    masks: Optional[Iterable[np.ndarray]],
    *,
    bg_rgb: tuple[int, int, int],
) -> np.ndarray:
    image = np.asarray(rgb, dtype=np.uint8).copy()
    if not masks:
        return image
    bg = np.array(bg_rgb, dtype=np.uint8).reshape(1, 1, 3)
    covered = np.zeros(image.shape[:2], dtype=bool)
    for mask in masks:
        covered |= np.asarray(mask).astype(bool)
    image[covered] = bg
    return image


def extract_json_string_list(raw_text: str) -> List[str]:
    text = str(raw_text or "").strip()
    if not text:
        return []
    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end >= start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, str)]


def normalize_prompt_text(text: str) -> str:
    s = str(text or "").strip().lower()
    s = re.sub(r"^[\-\d\.\)\s]+", "", s)
    s = re.sub(r"[_/]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def filter_prompt_candidates(
    candidates: Iterable[str],
    *,
    max_prompts: int = 32,
    banned_words: Optional[set[str]] = None,
) -> List[str]:
    banned = set(DEFAULT_BANNED_PROMPT_WORDS if banned_words is None else banned_words)
    out: List[str] = []
    seen = set()
    for item in candidates:
        s = normalize_prompt_text(item)
        if not s or s in seen:
            continue
        words = s.split()
        if len(words) == 0 or len(words) > 3:
            continue
        if any(w in banned for w in words):
            continue
        if s in banned:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= int(max_prompts):
            break
    return out


def expand_segmentation_prompts_with_vlm(
    *,
    image_rgb: np.ndarray,
    view_name: str,
    bg_rgb: tuple[int, int, int],
    save_json_path: Optional[Path] = None,
    existing_masks: Optional[Iterable[np.ndarray]] = None,
    max_prompts: int = 32,
    banned_words: Optional[set[str]] = None,
) -> List[str]:
    query_rgb = mask_out_regions(image_rgb, existing_masks, bg_rgb=bg_rgb)
    query_image = Image.fromarray(query_rgb)
    prompt = SEGMENTATION_PROMPT_EXPANSION_TEMPLATE.format(
        view_name=str(view_name).strip() or "scene",
        max_prompts=int(max_prompts),
    )
    raw = codex(prompt, query_image)
    expanded = extract_json_string_list(raw)
    filtered = filter_prompt_candidates(
        expanded,
        max_prompts=max_prompts,
        banned_words=banned_words,
    )
    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        with save_json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "vlm_raw": raw,
                    "vlm_prompts": expanded,
                    "filtered_vlm_prompts": filtered,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
    return filtered
