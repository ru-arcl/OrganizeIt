import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

from PIL import Image

from organize_it import progress

from . import prompts as prompt_module
from .tidy_plan import build_planner_prompt, parse_planner_v2_output
from .vlm import codex, codex_image


def _ensure_image(image: Union[str, Image.Image]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, str):
        return Image.open(image)
    raise TypeError("image 必须是 PIL.Image 或文件路径字符串")


def _parse_item_types(objects_text: str) -> List[str]:
    raw = objects_text.replace("\n", " ").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def generate_goal_image(
    rgb_image: Union[str, Image.Image],
    user_prompt: Optional[str] = None,
    reference_image: Optional[Union[str, Image.Image]] = None,
    output_path: Optional[str] = None,
) -> Tuple[Image.Image, List[str]]:
    """Goal image generation with a VLM planner step (v6 -- planner_v2).

    Pipeline:
      0. (optional) ``codex`` on the reference image -> a short style summary.
      1. ``codex`` on the current RGB with the user's stated direction (+ ref
         summary) baked into ``Planner_UserAligned_PROMPT_v2``. The planner
         FIRST infers a working intent from the scene when the user did not
         give a concrete direction, THEN writes a 3-5 sentence layout plan.
         Output is parsed into (working_intent, plan).
      2. ``codex_image`` on the current RGB with the plan -> goal.png.
      3. ``codex`` on goal.png -> the segmentable-noun list (objects.txt)
         that SAM3 / DINOv3 consume in Step 2.

    v6 vs v5: v5 fell back to ``DEFAULT_USER_INTENT_DINING`` whenever the
    user didn't supply a prompt, which forced a dining setup onto every
    scene (including pure-workspace scenes). v6 passes "(not specified)" to
    the v2 planner and lets the VLM ground the intent in the actual items
    on the table. ``plan.txt`` now also records the inferred
    ``[WORKING_INTENT]`` block for debugging.
    """
    rgb_image = _ensure_image(rgb_image)
    ref_image = _ensure_image(reference_image) if reference_image else None

    # Step 0: optional reference style extraction.
    reference_style_summary: Optional[str] = None
    if ref_image is not None:
        reference_style_summary = codex(prompt_module.ReferImg_Extractor_PROMPT, ref_image)

    # Step 1: planner v2 -- VLM first infers a working intent from the scene
    # when the user did not give a concrete direction, then writes the plan.
    user_prompt_stripped = user_prompt.strip() if user_prompt and user_prompt.strip() else ""
    planner_prompt, planner_user_intent = build_planner_prompt(user_prompt, reference_style_summary)
    planner_output = codex(planner_prompt, rgb_image).strip()
    working_intent, plan = parse_planner_v2_output(planner_output)

    if output_path:
        os.makedirs(output_path, exist_ok=True)
        goal_path = os.path.join(output_path, "goal.png")
        plan_path = os.path.join(output_path, "plan.txt")
        objects_path = os.path.join(output_path, "objects.txt")

        plan_lines: List[str] = [
            "[GOAL_GENERATION]",
            "mode=planner_v2_then_edit",
            "",
            "[USER_DIRECTION]",
            planner_user_intent,
        ]
        if user_prompt_stripped and user_prompt_stripped != planner_user_intent:
            plan_lines.extend(["", "[RAW_USER_PROMPT]", user_prompt_stripped])
        if reference_style_summary:
            plan_lines.extend(["", "[REFERENCE_STYLE_SUMMARY]", reference_style_summary])
        if working_intent:
            plan_lines.extend(["", "[WORKING_INTENT]", working_intent])
        plan_lines.extend(["", "[PLAN]", plan])
        Path(plan_path).write_text("\n".join(plan_lines).strip() + "\n", encoding="utf-8")
        progress.update(ready="plan", stage="Generating goal image")

    # Step 2: editor -- consume the plan + current image -> goal.png.
    editor_prompt = prompt_module.Image_Editor_UserAligned_PROMPT.format(plan=plan)
    goal_image = codex_image(editor_prompt, rgb_image)

    if output_path:
        goal_image.save(goal_path)
        progress.update(ready="goal", stage="Identifying goal objects")

    # Step 3: objects extractor for downstream SAM3 prompts.
    objects_text = codex(prompt_module.Objects_Extractor_FromGoal_PROMPT, goal_image)
    objects = _parse_item_types(objects_text)

    if output_path:
        Path(objects_path).write_text("\n".join(objects) + "\n", encoding="utf-8")

    return goal_image, objects
