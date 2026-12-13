Unrecognized_Items_Identification_PROMPT = """
You are a visual recognition system.
Task:
You are given:
An image.
A list of candidate object names.
Your job is to select the ONE item from the list that best matches the main object in the image.
Rules (very important):
You MUST choose exactly one name from the provided list.
The chosen name must be copied EXACTLY as written in the list.
Do NOT modify wording.
Do NOT add articles (no "a", "an", "the").
Do NOT output explanations.
Do NOT describe the image.
Do NOT output confidence.
Do NOT output punctuation.
Do NOT output multiple words unless the candidate itself contains spaces.
If uncertain, still choose the closest match from the list.
Output format:
Output ONLY the selected object name.
Nothing else.
Candidate list:
{candidate_list}
"""

OverSegmentation_Merge_PROMPT = """
You are given one segmentation visualization image of the current desk scene.

Each visible instance already has a text label drawn on the image.
Your task is ONLY to decide whether some instance masks should be merged because they are over-segmented parts of the same real object.

Critical decision rule:
- Do NOT merge based on name similarity, text similarity, or id naming patterns.
- Merge ONLY when you can visually confirm they are actually one physical object split into multiple mask parts.
- Also merge when multiple segmented parts together form one macro-level carried/attached object set that should be treated as a single object in manipulation, for example keys attached to a wallet or keychain attached to another item.
- If they are separate physical objects (even with same/similar names), do NOT merge.
- A mask must point to a single movable item, e.g. if multiple building block stacking on together, you should not merge them into one, unless two masks are covering the same building block.

You must follow these rules strictly:
1. If no merge is needed, output exactly:
[]
2. If merges are needed, output ONLY a Python-style list of lists of instance ids, for example:
[['tissue_box_1', 'tissue_box_2'], ['id_1', 'id_2', 'id_3']]
3. Each inner list means these ids should be merged into one object.
4. Do not output explanations.
5. Do not output markdown code fences.
6. Only use ids from the candidate list below.
7. Do not create singleton groups (group size must be >= 2).
8. If uncertain, prefer conservative behavior (output [] or fewer merges).
9. Never merge only because labels/ids look related.

Candidate instance ids:
{instance_id_list}
"""

OutsideTable_Filter_PROMPT = """
You are given one segmentation visualization image of the current desk scene.

Each visible instance already has a text label drawn on the image.
Your task is ONLY to identify instance ids that should be removed because they are clearly outside the tabletop work area or clearly not on the desk surface.

Critical decision rule:
- Remove ONLY when you can visually confirm the instance is not supported by the tabletop, is fully off the desk, or clearly belongs to background/outer scene clutter rather than a tabletop object.
- Do NOT remove an instance merely because it is not the main target object.
- Do NOT remove an instance if it still appears to be a normal tabletop object on the desk.
- Do NOT remove an object that is partially beyond the table edge if it still appears stably resting on the tabletop.
- If uncertain, keep it.

You must follow these rules strictly:
1. If no removal is needed, output exactly:
[]
2. If removals are needed, output ONLY a Python-style list of instance ids, for example:
['box_2', 'cup_1']
3. Do not output explanations.
4. Do not output markdown code fences.
5. Only use ids from the candidate list below.
6. If uncertain, prefer conservative behavior (output [] or fewer removals).

Candidate instance ids:
{instance_id_list}
"""

ReferImg_Extractor_PROMPT = """
You are given one reference image of a well-organized desk.

Another planning model will organize a different desk using only your output.
That planning model will NOT see this reference image.

Your task is to convert the reference desk into a reusable organization prior.

Do NOT:

describe the image

mention specific visual details

give pixel locations or coordinates

write long explanations

Instead, abstract the desk into spatial regions and explain what types of items belong to each region, and what the desk is optimized for.

Output ONLY the following block:

[STRATEGY_SUMMARY_START]

Desk region layout

Define 3–7 semantic regions of a typical desk and what each region is used for.

Format:
[Region name]: typical item types placed here

Example region names you may use:
center working zone, front interaction zone, back storage zone, left accessory zone, right accessory zone, corner miscellaneous zone, edge cable/charging zone

Overall organization logic

Write 4–7 short principles explaining the spatial logic behind the arrangement.

Focus on intent and usage, for example:

what the desk is mainly used for

which items are prioritized for accessibility

which items are pushed away

how distraction is minimized

how workspace is kept clear

Each principle should be one sentence and generalizable to other desks.

[STRATEGY_SUMMARY_END]

Do not output anything outside the block.
"""

Objects_Extractor_FromGoal_PROMPT = """
List the physical objects visible on the desk in this image as a single
comma-separated line. These will be used as text prompts for an image
segmenter (SAM3), so each item must be a concrete, segmentable noun.

Output format: one line, lowercase, comma-separated, no extra text.
Example: plate, fork, knife, teaspoon, teapot, bowl

Rules:
- Include only concrete, visible, movable objects on the desk.
- Use specific short singular nouns (e.g., pen, bottle, bowl, plate, spoon,
  box, wine glass). For duplicates, still list the noun only once.
- A rigid electronic device with an attached cable must be named by the rigid
  device (e.g. usb-c hub, docking station, multiport adapter), not just cable.
  Do not list its permanently attached cable as a separate object.
- Do NOT include the table, background, walls, counters, or floor.
- Do NOT include broad categories (tableware, drinkware, stationery, etc).
- Do not add any words or punctuation beyond commas.
"""

Planner_UserAligned_PROMPT_v2 = """
You are a careful table-arrangement planner. The image shows a messy table with several items on it. Your job is to write a concrete plan for rearranging the items so the table matches what the user is likely about to do.

USER'S STATED DIRECTION (may be "(not specified)"):
{user_intent}

REFERENCE STYLE (optional, may be "(none provided)"):
{reference_style_summary}

Step A -- Determine the WORKING INTENT (one short sentence):
- If the user's stated direction is concrete and actionable (e.g. "dining setup", "free up workspace", "meeting setup", "ready to read"), restate it as the working intent and move on.
- Otherwise (stated direction is "(not specified)" or too vague like "tidy up" / "organize this"), OBSERVE the scene and INFER a meaningful working intent:
  * Look at which item types are actually present on the table and ask: what activity do these items collectively suggest the user is about to do RIGHT NOW?
  * Examples of plausible inferences:
    - plates / bowls / cutlery / cups + food items present -> "single-person dining; the user is about to eat at this table".
    - plates / bowls / cookware plus condiment bottles / jars / seasoning containers, with no laid-out place setting (no cutlery arranged for a diner, no ready-to-eat food) -> "kitchen counter cleanup; the user is clearing and resetting a kitchen work surface: dishware nested and grouped, condiments gathered together, the working area left clear".
    - laptop / notebook / pens / papers present -> "workspace / note-taking; the user is about to work or take notes at this table".
    - books / reading lamp / mug present -> "reading nook; the user is about to read at this table".
    - mostly drinkware (bottles / cans / glasses) and snacks -> "casual drinks; the user is about to have a drink at this table".
    - mixed clutter with no dominant activity signal -> "general tidy: group same-class items, no special zoning, just clean and aligned".
  * Pick the SINGLE most plausible intent given the dominant items; do not list multiple options. Do NOT default to dining unless dining items are actually present.
- If the user's stated direction is concrete but the scene clearly cannot support it (e.g. user says "dining setup" but the table only has a laptop and no dining items), still follow the user's stated direction -- the user's direction always wins over what the scene suggests.

Step B -- Plan the layout based on the working intent:
1. Identify every visible item type on the table.
2. Decide each item's target position based on the working intent. Examples to ground your reasoning:
   * "free up workspace" / "clear desk" -> push items toward the BACK and SIDES of the table; leave the FRONT-CENTER clear.
   * "single-person dining" / "ready to eat" -> plate or bowl roughly center-front (toward the diner); fork left of the plate; knife right of the plate (blade facing the plate); spoon right of the knife; drinkware (cup / glass / can / bottle / pitcher) at the upper-right; condiments / boxes / accessories grouped to the upper or side area, not in the eating zone; nothing on top of the plate.
   * "meeting setup" / "ready to take notes" -> laptop or notebook front-center; pens and small items at one side; cables / chargers grouped away.
   * "reading nook" -> book front-center, mug at upper-right, other items pushed to the sides.
   * "general tidy" -> group same-class items, align edges with the table, no special zoning.
3. General common-sense rules:
   - Items should sit horizontal/vertical relative to the table edges; no arbitrary tilt.
   - Plausible physics: items rest on the table; no unnatural stacking (books/boxes are fine to stack flat).
   - Don't place items on top of plates or bowls when the user is about to use them.
   - Duplicates of the same item type can sit next to each other if no obvious single-slot exists.

The working intent is the HIGHEST priority -- if a common-sense rule conflicts with the working intent, follow the intent.

Output format (exactly these two labeled sections, no extra prose before or after):
[WORKING_INTENT]
<one short sentence stating the working intent. If you inferred it from the scene, briefly note the items that drove the inference, e.g. "Inferred dining setup (plate + fork + cup present)." If the user stated it, just restate it.>

[PLAN]
<3-5 sentences in plain English describing the goal layout. Mention each visible item type and its target position. Describe orientation only when it actually matters, and AVOID the bare words "horizontal" / "vertical" -- they are ambiguous to the downstream image editor (horizontal in the image frame? parallel to which table edge?) and tend to flip elongated items like cutlery into the wrong pose. When orientation does not matter, just give the position and let the editor place the item naturally. When it does matter, anchor it to something concrete instead, e.g. "handle toward the diner", "long axis pointing away from the diner", "spine parallel to the left table edge". If you nonetheless use "horizontal" or "vertical", you MUST qualify it with the reference frame and the axis (relative to what, and along which direction). Do not include item counts, editing-process commentary, or numbered steps -- just the spatial plan.>
"""

Image_Editor_UserAligned_PROMPT = """
Edit the image to produce this goal arrangement on the same table:

{plan}

Constraints:
- Same number of objects -- do not add or remove anything.
- Same camera viewpoint, same lighting, same table.
- Items rest flat on the table (gravity) and align horizontal/vertical with the table edges.
"""
