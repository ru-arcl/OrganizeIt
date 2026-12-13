"""Shared tidy-plan generation (stage 1 of goal image generation).

`goal_image_generation` runs a planner VLM call before it edits the image: the
planner reads the current RGB plus the user's stated direction and returns a
working intent and a 3-5 sentence layout plan. That plan does not depend on the
goal image -- it is what the goal image is generated *from*.

The pure-VLM branch needs exactly the same plan without generating a goal image,
so the planner call lives here and both callers share it. The plan is cached at
the scene top level as `tidy_plan.json` so whichever branch runs first pays for
the VLM call and the other reuses it.
"""

from __future__ import annotations

from typing import Optional, Tuple


from . import prompts as prompt_module


NOT_SPECIFIED = "(not specified)"
NO_REFERENCE = "(none provided)"

# codex defaults to 300s, which a batch running several VLM calls at once
# regularly overruns.


def parse_planner_v2_output(text: str) -> Tuple[str, str]:
    """Split the v2 planner output into (working_intent, plan).

    v2 output format is:
        [WORKING_INTENT]
        <one short sentence>

        [PLAN]
        <3-5 sentences>

    If the VLM ignores the labeled-section contract and just returns prose, we
    fall back to treating the whole text as the plan and leaving the inferred
    intent empty. Downstream only needs the plan, so this degrades gracefully
    rather than failing the scene.
    """
    intent_tag = "[WORKING_INTENT]"
    plan_tag = "[PLAN]"
    if intent_tag in text and plan_tag in text:
        intent_part, _, rest = text.partition(intent_tag)
        intent_body, _, plan_part = rest.partition(plan_tag)
        return intent_body.strip(), plan_part.strip()
    return "", text.strip()


def build_planner_prompt(
    user_prompt: Optional[str],
    reference_style_summary: Optional[str] = None,
) -> Tuple[str, str]:
    """Return (prompt, user_direction) for the stage-1 planner call."""
    user_direction = user_prompt.strip() if user_prompt and user_prompt.strip() else NOT_SPECIFIED
    prompt = prompt_module.Planner_UserAligned_PROMPT_v2.format(
        user_intent=user_direction,
        reference_style_summary=reference_style_summary or NO_REFERENCE,
    )
    return prompt, user_direction
