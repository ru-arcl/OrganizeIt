"""VLM layout-DSL construction and validation.

This module only constructs symbolic tabletop layout constraints. It does not
use goal masks, goal matching, depth, RecGen, or pose estimation.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from organize_it.modules.object_id_utils import is_table_object_id
from organize_it.modules.sam3 import draw_segmentation_labels
from organize_it.modules.vlm import codex


LOG = logging.getLogger(__name__)

PROMPT_NAME = "layout_dsl_prompt.txt"
RESPONSE_NAME = "layout_dsl_response.txt"
DSL_NAME = "layout_dsl.json"
VALIDATION_NAME = "layout_dsl_validation.json"
CURRENT_LABELS_NAME = "layout_current_segmentation.png"
OBJECT_ID_MAP_NAME = "layout_object_id_map.json"
PREVIEW_NAME = "layout_dsl_topdown.png"
PREVIEW_POSES_NAME = "layout_dsl_topdown_poses.json"
DSL_MAX_ATTEMPTS = 3

FIELDS = ("x", "y", "rotation")
OK = "ok"
UNDEFINED = "undefined"

# The goal-image path resolves a "custom" yaw from goal-image pose estimation.
# The pure-VLM path has no goal image, so it swaps "custom" for "delta", where
# the VLM states the counter-clockwise rotation to apply to the object's current
# orientation itself. Each path only accepts the axes it can actually execute.
DEFAULT_ALIGN_AXES = frozenset({"horizontal", "vertical", "any", "custom"})


LAYOUT_DSL_GUIDE = """# VLM Layout Constraint Guide
 
你的任务：从一张整理好的目标桌面图，推理出一组可执行的 layout constraint（DSL），
描述每个物体应该被放到桌面上的什么位置、以什么朝向放置。
 
这不是标注任务。所有几何关系都必须绑定到输入物体列表中的 `object_id`。
 
## 输入
 
1. **当前场景图**：真实的凌乱桌面。图中每个待整理物体带有 segmentation mask 和一个数字标号。
2. **目标图**：整理好的桌面。**没有 segmentation，没有数字标号**。这是你要解析的几何目标。
3. **物体字典**：key 是当前场景图上的数字标号，value 是输出 constraint 时必须使用的 `object_id`。
例如：
 
```json
{
  "1": "dinner_plate",
  "2": "fork",
  "3": "knife",
  "4": "cup"
}
```
 
数字标号只用于在当前场景图中定位物体。**输出中只允许出现 `object_id`。**
 
物体字典是权威列表：字典中的每个物体都必须在输出中被完全定义，不允许创造字典外的物体。
目标图中出现但不在字典里的东西（背景、桌布、装饰）一律忽略。
 
如果某个字典中的物体在目标图中不明显或被遮挡，仍然必须为它输出约束——按图中已有结构和
场景常识推断它的合理位置。
 
## 坐标系与朝向
 
图像是**人坐在桌前、由近及远的俯斜视视角**：桌面长边与图像上下底边平行；图像自下而上，
对应视线从靠近自己的一侧走向远离自己的一侧。
 
在此视角下，桌面归一化坐标系为：
 
- `x`：向右为正，向左为负。桌面中心为 `0`，左右边缘接近 `-1` / `1`。
- `y`：**沿桌面远离自己（图像上方）为正**，靠近自己（图像下方）为负。桌面中心为 `0`。
- `yaw`：绕桌面法线（垂直桌面、与重力反向的轴）的旋转角。这是物体唯一的朝向自由度。
坐标是桌面归一化量，不是物理长度。你不需要毫米级精度，也不需要估计具体角度数值——
目标是构建稳定、可执行、结构正确的几何关系。
 
朝向只能通过 `align_axis` 定义，取值：
 
- `"vertical"`：物体主轴与 **y 轴**对齐（指向远离/靠近自己的方向）。
- `"horizontal"`：物体主轴与 **x 轴**对齐（左右方向）。
- `"custom"`：明确可见的斜放，既非 x 轴也非 y 轴对齐。具体角度由下游 pose estimation 补齐。
- `"any"`：朝向无意义或不重要（圆盘、碗、杯等旋转对称物体）。
## 输出格式
 
只输出一个 JSON object。不要输出任何解释文字、Markdown 或代码块围栏。顶层只有 `constraints`：
 
```json
{
  "constraints": [
    {"type": "table_xy", "object": "dinner_plate", "x": 0.0, "y": 0.0},
    {"type": "align_axis", "object": "dinner_plate", "axis": "any"}
  ]
}
```
 
## 三条硬性规则
 
DSL 从上到下顺序解析。每个 constraint 会**写入**某些字段，某些还会**读取** anchor 的字段。
 
**规则 1 — 完备性。** 字典中每个物体的 `x`、`y`、`yaw` 三个字段都必须被写入。
 
**规则 2 — 单赋值。** 每个字段只能被写入**恰好一次**。同一个字段被写两次会立即触发 over-define
并导致整个 DSL 失败。
 
**规则 3 — 依赖顺序。** 一个 constraint 读取的 anchor 字段，必须在它之前已经被写入。
 
输出前逐个物体自检一遍：x 写了几次？y 写了几次？yaw 写了几次？都必须是 1。
 
## 摆放层级（level）
 
物体分属不同的摆放层级：直接放在桌面上的是一层，堆叠在其它物体上的（`on_top_of`）或插在
holder 中的（`in_holder`）是另一层。
 
`evenly_spaced_from_anchor` **只能作用于同一层级的物体**。放在盘子上的面包不能和桌面上的
刀叉盘子参与同一个 even-space group。
 
`in_same_vertical_line` 和 `in_same_horizontal_line` 没有这个限制，可以跨层级使用。
 
## Constraint 参考
 
只允许使用下列 type 和字段名。每条都标注了它读写哪些字段。
 
### table_x / table_y / table_xy
 
以桌面为 anchor 的绝对定位，不依赖任何其它物体。
 
```json
{"type": "table_x",  "object": "cup", "x": 0.3}
{"type": "table_y",  "object": "cup", "y": 0.2}
{"type": "table_xy", "object": "plate", "x": -0.2, "y": 0.1}
```
 
- 写入：`table_x` → `object.x`；`table_y` → `object.y`；`table_xy` → `object.x` 和 `object.y`。
- 读取：无。
用于基准物体，或某一根轴在图中无法由物体间关系刻画、只能直接读出绝对位置的情况。
 
### align_axis
 
```json
{"type": "align_axis", "object": "fork", "axis": "vertical"}
```
 
- 写入：`object.yaw`。
- 读取：无。
### in_same_vertical_line
 
让多个物体共享同一个 `x`（同列、中心竖直对齐）。
 
```json
{"type": "in_same_vertical_line", "objects": ["monitor", "keyboard"], "anchor": "monitor"}
```
 
- 写入：`objects` 中除 `anchor` 外所有物体的 `x`。
- 读取：`anchor.x`。
- `anchor` 必须在 `objects` 内。允许跨层级。
### in_same_horizontal_line
 
让多个物体共享同一个 `y`（同排、中心水平对齐）。
 
```json
{"type": "in_same_horizontal_line", "objects": ["keyboard", "mouse"], "anchor": "keyboard"}
```
 
- 写入：`objects` 中除 `anchor` 外所有物体的 `y`。
- 读取：`anchor.y`。
- `anchor` 必须在 `objects` 内。允许跨层级。
### evenly_spaced_from_anchor
 
沿单根轴等距排列多个**同层级**物体。
 
```json
{
  "type": "evenly_spaced_from_anchor",
  "objects": ["fork", "plate", "knife"],
  "anchor": "plate",
  "axis": "x",
  "mode": "footprint",
  "order": ["fork", "plate", "knife"],
  "spacing": 0.03
}
```
 
- 写入：`objects` 中除 `anchor` 外所有物体在 `axis` 轴上的坐标。
- 读取：`anchor` 在 `axis` 轴上的坐标。
- `axis`：`"x"` 或 `"y"`。
- `mode`：`"obj_center"` 为中心间距，`"footprint"` 为外轮廓边缘到边缘的间距（更利于避免碰撞，
  作为默认选择）。
- `order`：沿该轴从小到大的物体顺序。
- `spacing`：桌面归一化尺度下的间距。
- 只定义一根轴；另一根轴通常由 same-line constraint 或 `table_x` / `table_y` 补足。
使用策略：先用其它 constraint 把这一组里最有参照意义的物体（通常是场景的基准物体，或紧邻基准
物体的那个）在该轴上定义好，再以它作为 anchor 展开整组。
 
### x_offset_from / y_offset_from / xy_offset_from
 
单轴或双轴的相对偏移。
 
```json
{"type": "x_offset_from",  "object": "knife", "anchor": "plate", "dx": 0.25}
{"type": "y_offset_from",  "object": "cup",   "anchor": "plate", "dy": 0.2}
{"type": "xy_offset_from", "object": "cup",   "anchor": "plate", "dx": 0.25, "dy": 0.2}
```
 
语义：`object.x = anchor.x + dx`，`object.y = anchor.y + dy`。
`dx > 0` 表示 object 在 anchor 右侧；`dy > 0` 表示 object 在 anchor 更远离自己的一侧。
 
- 写入：对应的 `object.x` 和/或 `object.y`。
- 读取：对应的 `anchor.x` 和/或 `anchor.y`。
只需要定义一根轴时，用单轴版本，不要用 `xy_offset_from` 顺手把另一根轴也写了——那会和
same-line constraint 撞车，触发 over-define。
 
### on_top_of
 
朴素的堆叠/承托关系：`object` 平放在 `anchor` 上面。碗在盘子上、勺子在碗上、面包在面包篮里，
都用这一条表达上下关系。
 
```json
{"type": "on_top_of", "object": "bread", "anchor": "bread_basket"}
```
 
- 写入：**无字段**。
- 读取：无。
`on_top_of` **只声明层级关系，不定义 `x` / `y` / `yaw`**。这三个字段仍然必须由其它 constraint
写入。同中心叠放时，用 `xy_offset_from` 写 `dx: 0, dy: 0`。
 
### in_holder
 
细长物体以**竖立插入**的姿态放进能保持该姿态的 holder（笔插在笔筒里、勺子插在杯子里）。
这不是通用的"物体在容器内"关系——正常平放的物体用 `on_top_of`。
 
```json
{"type": "in_holder", "object": "pen", "holder": "pen_holder"}
```
 
- 写入：`object.x`、`object.y`、`object.yaw`（**三个字段一次写完**）。
- 读取：`holder.x`、`holder.y`。
因此使用 `in_holder` 的物体**不需要也不允许**再被任何其它 constraint 定义，包括 `align_axis`。
 
## 生成流程
 
1. **锚定基准。** 在目标图中找出一到两个显著、位置可靠的大物体（盘子、键盘、托盘、砧板），
   用 `table_xy` 给出它们的绝对位置。
2. **由近及远展开。** 围绕基准物体，把与它有清晰几何关系的物体逐个定义出来；再以这些新定义的
   物体为 anchor，继续向外展开。选择 constraint 时遵循下面的优先级。
3. **补朝向。** 除 `in_holder` 的物体外，为每个物体补一条 `align_axis`。不确定或旋转对称时用
   `"any"`。
4. **自检。** 逐个物体确认 x / y / yaw 各被写入恰好一次，且所有被读取的 anchor 字段都在读取
   之前已被写入。
### Constraint 选择优先级
 
- 若多个物体的中心在图中明显上下对齐 → `in_same_vertical_line` 定义共享 `x`。
- 若多个物体的中心在图中明显左右成一排 → `in_same_horizontal_line` 定义共享 `y`。
- 在同线的基础上，若该行/列的间距明显近似一致 → `evenly_spaced_from_anchor` 定义另一根轴。
  间距不一致，就用若干 `x_offset_from` / `y_offset_from` 逐个定义另一根轴。
- 两个物体之间存在独立的二维相对位置时，用 `xy_offset_from`。
- 在图中与任何物体都没有可靠几何关系的物体，用 `table_xy` 直接定义它在目标图中的绝对位置。
- 堆叠关系用 `on_top_of` 声明层级，再补 offset 和 `align_axis`；竖立插入关系用 `in_holder`。
绝不要把一排明显同线的物体写成 `xy_offset_from` 链——那会丢掉"同排""等距"这两个结构 prior，
误差还会沿链累积。
 
关系必须对执行有帮助，且能被目标图或稳定常识支持。不要为了结构复杂而堆关系。
 
## 示例
 
### 示例一：同线 + 等距
 
物体：`{"1": "plate", "2": "fork", "3": "knife", "4": "cup"}`
 
目标图：盘子在中心偏左；叉子在盘子正左、刀在盘子正右，三者中心成一横排、间距相当；
杯子在盘子右上方。
 
```json
{
  "constraints": [
    {"type": "table_xy", "object": "plate", "x": -0.1, "y": 0.0},
    {"type": "align_axis", "object": "plate", "axis": "any"},
 
    {"type": "in_same_horizontal_line", "objects": ["plate", "fork", "knife"], "anchor": "plate"},
    {
      "type": "evenly_spaced_from_anchor",
      "objects": ["fork", "plate", "knife"],
      "anchor": "plate",
      "axis": "x",
      "mode": "footprint",
      "order": ["fork", "plate", "knife"],
      "spacing": 0.03
    },
    {"type": "align_axis", "object": "fork", "axis": "vertical"},
    {"type": "align_axis", "object": "knife", "axis": "vertical"},
 
    {"type": "xy_offset_from", "object": "cup", "anchor": "plate", "dx": 0.25, "dy": 0.25},
    {"type": "align_axis", "object": "cup", "axis": "any"}
  ]
}
```
 
刀叉与盘子同一横排，`y` 由 `in_same_horizontal_line` 一次写完；三者沿 x 轴间距相当，`x` 由
`evenly_spaced_from_anchor` 写入，anchor 取位置最可靠的盘子。杯子不在这条横线上，用
`xy_offset_from` 单独定义。
 
### 示例二：跨层级、插入、单轴 constraint
 
物体：`{"1": "monitor", "2": "keyboard", "3": "mousepad", "4": "mouse", "5": "notebook",
"6": "pen_holder", "7": "pen"}`
 
目标图：显示器在桌面远端中央，键盘在它正下方；鼠标垫在键盘右侧、与键盘同排，鼠标居中放在
鼠标垫上；笔记本在键盘左侧，长边指向远离自己的方向；笔筒在桌面左后方，笔插在笔筒里。
 
```json
{
  "constraints": [
    {"type": "table_xy", "object": "monitor", "x": 0.0, "y": 0.65},
    {"type": "align_axis", "object": "monitor", "axis": "horizontal"},
 
    {"type": "in_same_vertical_line", "objects": ["monitor", "keyboard"], "anchor": "monitor"},
    {"type": "table_y", "object": "keyboard", "y": -0.15},
    {"type": "align_axis", "object": "keyboard", "axis": "horizontal"},
 
    {"type": "in_same_horizontal_line", "objects": ["keyboard", "mousepad"], "anchor": "keyboard"},
    {"type": "x_offset_from", "object": "mousepad", "anchor": "keyboard", "dx": 0.4},
    {"type": "align_axis", "object": "mousepad", "axis": "horizontal"},
 
    {"type": "on_top_of", "object": "mouse", "anchor": "mousepad"},
    {"type": "xy_offset_from", "object": "mouse", "anchor": "mousepad", "dx": 0.0, "dy": 0.0},
    {"type": "align_axis", "object": "mouse", "axis": "vertical"},
 
    {"type": "xy_offset_from", "object": "notebook", "anchor": "keyboard", "dx": -0.45, "dy": 0.05},
    {"type": "align_axis", "object": "notebook", "axis": "vertical"},
 
    {"type": "table_xy", "object": "pen_holder", "x": -0.6, "y": 0.4},
    {"type": "align_axis", "object": "pen_holder", "axis": "any"},
 
    {"type": "in_holder", "object": "pen", "holder": "pen_holder"}
  ]
}
```
 
键盘的 `x` 来自 `in_same_vertical_line`（与显示器同列），`y` 需要单独给出，所以用 `table_y`
而不是 `table_xy`——否则 `x` 会被写第二次。鼠标垫的 `y` 来自 same-line，`x` 用单轴
`x_offset_from` 补足。鼠标与鼠标垫属于不同层级：`on_top_of` 只声明上下关系，它的 `x` / `y` / `yaw`
仍然分别由 `xy_offset_from` 和 `align_axis` 写入。笔用 `in_holder` 一次写完三个字段，因此
**没有**再为它写 `align_axis`。
 
"""


class LayoutDslError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RelationPlan:
    reads: tuple[tuple[str, str], ...]
    writes: tuple[tuple[str, str], ...]


def infer_layout_dsl(
    scene: Any,
    goal_image_path: str | Path,
    out_dir: str | Path,
    *,
    dsl_path: str | Path | None = None,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Render current labels, call the VLM, validate, and write artifacts."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dsl_out = Path(dsl_path) if dsl_path is not None else out / DSL_NAME
    dsl_out.parent.mkdir(parents=True, exist_ok=True)
    goal = Path(goal_image_path)
    if not goal.is_file():
        raise FileNotFoundError(goal)

    current_labels, object_id_map = render_current_labels(scene, out)
    prompt = build_m2_prompt(object_id_map)
    images = [str(current_labels), str(goal)]
    attempt_prompt = prompt
    dsl: dict[str, Any] | None = None
    for attempt in range(1, DSL_MAX_ATTEMPTS + 1):
        (out / f"attempt_{attempt}_{PROMPT_NAME}").write_text(attempt_prompt, encoding="utf-8")
        raw = codex(attempt_prompt, images, reasoning_effort=reasoning_effort)
        (out / f"attempt_{attempt}_{RESPONSE_NAME}").write_text(raw, encoding="utf-8")

        try:
            candidate = parse_layout_dsl_response(raw)
            validation = validate_layout_dsl(object_id_map, candidate)
        except ValueError as exc:
            candidate = None
            validation = {
                "ok": False,
                "objects": {},
                "error": {
                    "code": getattr(exc, "code", "invalid_json"),
                    "message": str(exc),
                    "relation_index": None,
                },
            }
        (out / f"attempt_{attempt}_{VALIDATION_NAME}").write_text(
            json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if validation.get("ok") is True:
            dsl = candidate
            dsl_out.write_text(json.dumps(dsl, indent=2, ensure_ascii=False), encoding="utf-8")
            (out / PROMPT_NAME).write_text(attempt_prompt, encoding="utf-8")
            (out / RESPONSE_NAME).write_text(raw, encoding="utf-8")
            (out / VALIDATION_NAME).write_text(
                json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            break

        error = validation.get("error") or {}
        if attempt == DSL_MAX_ATTEMPTS:
            (out / PROMPT_NAME).write_text(attempt_prompt, encoding="utf-8")
            (out / RESPONSE_NAME).write_text(raw, encoding="utf-8")
            (out / VALIDATION_NAME).write_text(
                json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            raise LayoutDslError(
                str(error.get("code", "invalid_dsl")),
                f"layout DSL still invalid after {DSL_MAX_ATTEMPTS} attempts: "
                f"{error.get('message', validation)}",
            )
        LOG.warning(
            "[%s] layout DSL attempt %d/%d rejected (%s): %s",
            out.parent.name,
            attempt,
            DSL_MAX_ATTEMPTS,
            error.get("code", "unknown"),
            error.get("message", ""),
        )
        attempt_prompt = build_repair_prompt(
            prompt,
            raw,
            validation,
            candidate.get("constraints") if isinstance(candidate, dict) else None,
        )

    assert dsl is not None
    return {
        "layout_dsl": str(dsl_out),
        "validation": str(out / VALIDATION_NAME),
        "current_labels": str(current_labels),
        "object_id_map": str(out / OBJECT_ID_MAP_NAME),
        "constraints": dsl["constraints"],
    }


def build_m2_prompt(object_id_map: dict[str, str]) -> str:
    if not object_id_map:
        raise ValueError("object_id_map is empty")
    return (
        f"{LAYOUT_DSL_GUIDE}\n\n"
        "Now infer layout constraints using TWO attached images.\n\n"
        "Image 1 is the real current scene segmentation. It labels the REAL input objects with numeric ids. "
        "Use it to establish which object_id each number refers to and what each real object looks like. "
        "Do not copy the current scene's messy positions as the target layout.\n\n"
        "Image 2 is a tidy-scene reference image without segmentation labels. Use it as the target "
        "arrangement style and layout prior. "
        "It may miss some real objects, merge multiple real objects into one visible object, or contain extra objects "
        "that are not in the real inventory. The output must always arrange the REAL objects from Image 1 / the map below.\n\n"
        "Important reasoning rules:\n"
        "- If the tidy reference has one object but the real scene has multiple similar objects, arrange all real similar objects "
        "as an analogous group, preferably using same-line or evenly-spaced relations.\n"
        "- If the tidy reference has extra objects not present in the real inventory, ignore those extra objects.\n"
        "- If the tidy reference is missing a real object, infer a reasonable position from similar objects and common table layout.\n"
        "- Always output constraints for object_id values, never numeric ids.\n"
        "- Prefer structure priors such as in_same_horizontal_line, in_same_vertical_line, evenly_spaced_from_anchor, "
        "on_top_of, and in_holder only for upright insertion into a holder when visible or inferable.\n\n"
        "Numeric-id to object_id map for the real current scene:\n"
        f"{json.dumps(object_id_map, ensure_ascii=False, indent=2)}\n\n"
        "Return only the final JSON object with the top-level key constraints."
    )


def parse_layout_dsl_response(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise LayoutDslError("invalid_response", "VLM response must be a JSON object")
    return data


def render_current_labels(scene: Any, out_dir: str | Path) -> tuple[Path, dict[str, str]]:
    image_rgb = _ensure_rgb_uint8(getattr(scene, "rgb", None), "scene.rgb")
    objects = _layout_objects(scene)
    colors = _color_map(len(objects))
    overlay = image_rgb.copy().astype(np.float32)
    labels = []
    object_id_map: dict[str, str] = {}

    for index, (object_id, obj) in enumerate(objects, start=1):
        label = str(index)
        mask = _ensure_mask(getattr(obj, "mask", None), image_rgb.shape[:2], object_id)
        color = colors[index - 1]
        overlay[mask] = overlay[mask] * 0.5 + color * 0.5
        labels.append((label, mask, color))
        object_id_map[label] = object_id

    draw_segmentation_labels(overlay, labels)
    output = overlay.clip(0, 255).astype(np.uint8)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    image_path = out / CURRENT_LABELS_NAME
    cv2.imwrite(str(image_path), cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
    (out / OBJECT_ID_MAP_NAME).write_text(
        json.dumps(object_id_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return image_path, object_id_map


def validate_layout_dsl(
    object_id_map: dict[str, str] | Iterable[str],
    dsl: dict[str, Any],
    *,
    allowed_axes: Iterable[str] = DEFAULT_ALIGN_AXES,
) -> dict[str, Any]:
    object_ids = _object_ids_from_map(object_id_map)
    if set(dsl) != {"constraints"}:
        return _error_result(
            object_ids,
            "invalid_response",
            "layout DSL must contain exactly one top-level key: constraints",
            None,
        )
    constraints = dsl.get("constraints")
    if not isinstance(constraints, list):
        return _error_result(object_ids, "invalid_response", "constraints must be a list", None)
    state = RelationState(object_ids, allowed_axes=allowed_axes)
    return state.apply_all(constraints)


class RelationState:
    def __init__(self, object_ids: Iterable[str], *, allowed_axes: Iterable[str] = DEFAULT_ALIGN_AXES):
        ids = [str(object_id) for object_id in object_ids]
        if not ids:
            raise ValueError("object_ids is empty")
        if len(set(ids)) != len(ids):
            raise ValueError("object_ids must not contain duplicates")
        self._fields = {object_id: {field: False for field in FIELDS} for object_id in ids}
        self._on_top_pairs: tuple[tuple[str, str], ...] = ()
        # (object_id, field) -> (relation index, relation type) that wrote it, so an
        # over-define can name the constraint it collides with instead of only the
        # field. A VLM asked to repair its own DSL needs both ends of the conflict.
        self._writers: dict[tuple[str, str], tuple[int, str]] = {}
        self._allowed_axes = frozenset(str(axis) for axis in allowed_axes)
        if not self._allowed_axes:
            raise ValueError("allowed_axes is empty")

    def status(self) -> dict[str, dict[str, str]]:
        return {
            object_id: {field: OK if defined else UNDEFINED for field, defined in fields.items()}
            for object_id, fields in self._fields.items()
        }

    def apply_all(self, relations: Iterable[dict[str, Any]]) -> dict[str, Any]:
        relations = list(relations)
        try:
            self._on_top_pairs = self._collect_on_top_pairs(relations)
        except LayoutDslError as exc:
            return self._result(False, exc, None)
        for index, relation in enumerate(relations):
            try:
                self._apply_relation(relation, index)
            except LayoutDslError as exc:
                return self._result(False, exc, index)
        missing = [
            f"{object_id}.{field}"
            for object_id, fields in self._fields.items()
            for field, defined in fields.items()
            if not defined
        ]
        if missing:
            return self._result(
                False,
                LayoutDslError("incomplete_dsl", "undefined fields: " + ", ".join(missing)),
                None,
            )
        return self._result(True, None, None)

    def _collect_on_top_pairs(self, relations: Iterable[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
        pairs: list[tuple[str, str]] = []
        for relation in relations:
            if not isinstance(relation, dict) or relation.get("type") != "on_top_of":
                continue
            object_id = _known_object(self._fields, relation, "object")
            anchor = _known_object(self._fields, relation, "anchor")
            _require_distinct(object_id, anchor, "object", "anchor")
            pairs.append((object_id, anchor))
        return tuple(pairs)

    def _check_peer_group_layer(self, relation: dict[str, Any], object_ids: Iterable[str]) -> None:
        members = set(map(str, object_ids))
        for upper, lower in self._on_top_pairs:
            if upper in members and lower in members:
                raise LayoutDslError(
                    "mixed_stack_layer_group",
                    f"{relation.get('type')} cannot include both on_top_of upper object "
                    f"{upper!r} and lower support object {lower!r}",
                )

    def _result(self, ok: bool, error: LayoutDslError | None, relation_index: int | None) -> dict[str, Any]:
        result: dict[str, Any] = {"ok": ok, "objects": self.status()}
        if error is not None:
            result["error"] = {
                "code": error.code,
                "message": error.message,
                "relation_index": relation_index,
            }
        return result

    def _apply_relation(self, relation: dict[str, Any], index: int = -1) -> None:
        if not isinstance(relation, dict):
            raise LayoutDslError("invalid_relation", "relation must be an object")
        plan = self._plan_relation(relation)
        kind = str(relation.get("type"))
        for object_id, field in plan.reads:
            if not self._fields[object_id][field]:
                raise LayoutDslError(
                    "anchor_field_missing",
                    f"constraint #{index} ({kind}) reads {object_id}.{field}, "
                    f"but no earlier constraint has written it",
                )
        seen_writes = set()
        for object_id, field in plan.writes:
            key = (object_id, field)
            if key in seen_writes:
                raise LayoutDslError("duplicate_write", f"{object_id}.{field} is written more than once")
            if self._fields[object_id][field]:
                writer_index, writer_kind = self._writers.get(key, (-1, "unknown"))
                raise LayoutDslError(
                    "over_defined",
                    f"constraint #{index} ({kind}) writes {object_id}.{field}, "
                    f"which was already written by constraint #{writer_index} ({writer_kind}). "
                    f"Each field must be written exactly once -- drop one of the two, "
                    f"or switch the other axis to a single-axis constraint.",
                )
            seen_writes.add(key)
        for object_id, field in plan.writes:
            self._fields[object_id][field] = True
            self._writers[(object_id, field)] = (index, kind)

    def _plan_relation(self, relation: dict[str, Any]) -> RelationPlan:
        kind = _required_str(relation, "type")
        if kind == "table_x":
            _exact_keys(relation, {"type", "object", "x"})
            _required_number(relation, "x")
            return RelationPlan((), ((_known_object(self._fields, relation, "object"), "x"),))
        if kind == "table_y":
            _exact_keys(relation, {"type", "object", "y"})
            _required_number(relation, "y")
            return RelationPlan((), ((_known_object(self._fields, relation, "object"), "y"),))
        if kind == "table_xy":
            _exact_keys(relation, {"type", "object", "x", "y"})
            object_id = _known_object(self._fields, relation, "object")
            _required_number(relation, "x")
            _required_number(relation, "y")
            return RelationPlan((), ((object_id, "x"), (object_id, "y")))
        if kind == "align_axis":
            axis = _required_str(relation, "axis")
            if axis not in self._allowed_axes:
                raise LayoutDslError("invalid_parameter", f"align_axis.axis is invalid: {axis}")
            if axis == "delta":
                _exact_keys(relation, {"type", "object", "axis", "delta_deg"})
                _required_number(relation, "delta_deg")
            else:
                _exact_keys(relation, {"type", "object", "axis"})
            object_id = _known_object(self._fields, relation, "object")
            return RelationPlan((), ((object_id, "rotation"),))
        if kind == "in_same_vertical_line":
            _exact_keys(relation, {"type", "objects", "anchor"})
            anchor, targets = self._anchor_targets(relation)
            self._check_peer_group_layer(relation, (anchor, *targets))
            return RelationPlan(((anchor, "x"),), tuple((target, "x") for target in targets))
        if kind == "in_same_horizontal_line":
            _exact_keys(relation, {"type", "objects", "anchor"})
            anchor, targets = self._anchor_targets(relation)
            self._check_peer_group_layer(relation, (anchor, *targets))
            return RelationPlan(((anchor, "y"),), tuple((target, "y") for target in targets))
        if kind == "evenly_spaced_from_anchor":
            _exact_keys(relation, {"type", "objects", "anchor", "axis", "mode", "spacing", "order"})
            anchor, targets = self._anchor_targets(relation)
            self._check_peer_group_layer(relation, (anchor, *targets))
            axis = _required_str(relation, "axis")
            if axis not in {"x", "y"}:
                raise LayoutDslError(
                    "invalid_parameter", f"evenly_spaced_from_anchor.axis is invalid: {axis}"
                )
            mode = _required_str(relation, "mode")
            if mode not in {"obj_center", "footprint"}:
                raise LayoutDslError(
                    "invalid_parameter", f"evenly_spaced_from_anchor.mode is invalid: {mode}"
                )
            spacing = _required_number(relation, "spacing")
            if spacing < 0:
                raise LayoutDslError(
                    "invalid_parameter", "evenly_spaced_from_anchor.spacing must be non-negative"
                )
            self._validate_order(relation)
            return RelationPlan(((anchor, axis),), tuple((target, axis) for target in targets))
        if kind == "x_offset_from":
            _exact_keys(relation, {"type", "object", "anchor", "dx"})
            return self._offset_plan(relation, ("x",), ("dx",))
        if kind == "y_offset_from":
            _exact_keys(relation, {"type", "object", "anchor", "dy"})
            return self._offset_plan(relation, ("y",), ("dy",))
        if kind == "xy_offset_from":
            _exact_keys(relation, {"type", "object", "anchor", "dx", "dy"})
            return self._offset_plan(relation, ("x", "y"), ("dx", "dy"))
        if kind == "on_top_of":
            _exact_keys(relation, {"type", "object", "anchor"})
            object_id = _known_object(self._fields, relation, "object")
            anchor = _known_object(self._fields, relation, "anchor")
            _require_distinct(object_id, anchor, "object", "anchor")
            return RelationPlan((), ())
        if kind == "in_holder":
            _exact_keys(relation, {"type", "object", "holder"})
            object_id = _known_object(self._fields, relation, "object")
            holder = _known_object(self._fields, relation, "holder")
            _require_distinct(object_id, holder, "object", "holder")
            return RelationPlan(
                ((holder, "x"), (holder, "y")), ((object_id, "x"), (object_id, "y"), (object_id, "rotation"))
            )
        raise LayoutDslError("unknown_relation", f"unknown relation type: {kind}")

    def _anchor_targets(self, relation: dict[str, Any]) -> tuple[str, list[str]]:
        anchor = _known_object(self._fields, relation, "anchor")
        objects = _required_object_list(self._fields, relation, "objects")
        if anchor not in objects:
            raise LayoutDslError("invalid_parameter", "anchor must be included in objects")
        targets = [object_id for object_id in objects if object_id != anchor]
        if not targets:
            raise LayoutDslError("missing_target", "relation needs at least one target object")
        return anchor, targets

    def _validate_order(self, relation: dict[str, Any]) -> None:
        objects = _required_object_list(self._fields, relation, "objects")
        order = relation.get("order")
        if not isinstance(order, list) or not order:
            raise LayoutDslError(
                "missing_parameter", "evenly_spaced_from_anchor.order must be a non-empty list"
            )
        ordered = [_known_id(self._fields, value, "order") for value in order]
        if len(set(ordered)) != len(ordered):
            raise LayoutDslError(
                "invalid_parameter", "evenly_spaced_from_anchor.order must not contain duplicates"
            )
        if set(ordered) != set(objects):
            raise LayoutDslError(
                "invalid_parameter", "evenly_spaced_from_anchor.order must contain exactly objects"
            )

    def _offset_plan(
        self,
        relation: dict[str, Any],
        fields: tuple[str, ...],
        params: tuple[str, ...],
    ) -> RelationPlan:
        object_id = _known_object(self._fields, relation, "object")
        anchor = _known_object(self._fields, relation, "anchor")
        for param in params:
            _required_number(relation, param)
        _require_distinct(object_id, anchor, "object", "anchor")
        return RelationPlan(
            tuple((anchor, field) for field in fields), tuple((object_id, field) for field in fields)
        )


def render_layout_preview(
    scene: Any,
    dsl: dict[str, Any],
    out_dir: str | Path,
    *,
    table_size_m: tuple[float, float],
    image_name: str = PREVIEW_NAME,
    poses_name: str = PREVIEW_POSES_NAME,
) -> dict[str, str]:
    """Render a reference top-down layout using any6d_scaled_mesh XY bboxes."""
    object_ids = [object_id for object_id, _ in _layout_objects(scene)]
    validation = validate_layout_dsl(object_ids, dsl)
    if validation.get("ok") is not True:
        error = validation.get("error") or {}
        raise LayoutDslError(str(error.get("code", "invalid_dsl")), str(error.get("message", validation)))

    dims = _mesh_dims_norm(scene, object_ids, table_size_m)
    poses = compute_layout_poses(dsl["constraints"], object_ids, dims)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _draw_topdown_preview(out / image_name, table_size_m, poses, dims)
    (out / poses_name).write_text(
        json.dumps(
            {"objects": {k: {**poses[k], **dims[k]} for k in sorted(poses)}}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    return {"image": str(out / image_name), "poses": str(out / poses_name)}


def compute_layout_poses(
    constraints: list[dict[str, Any]],
    object_ids: list[str],
    dims: dict[str, dict[str, float]],
    rotations: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    poses: dict[str, dict[str, float | None]] = {
        object_id: {
            "x": None,
            "y": None,
            "rotation": None if rotations is None else float(rotations[object_id]),
        }
        for object_id in object_ids
    }
    for relation in constraints:
        if relation["type"] == "align_axis":
            object_id = relation["object"]
            if poses[object_id]["rotation"] is None:
                _set_field(poses, object_id, "rotation", _axis_rotation(relation, dims[object_id]))

    for relation in constraints:
        kind = relation["type"]
        if kind == "table_x":
            _set_field(poses, relation["object"], "x", relation["x"])
        elif kind == "table_y":
            _set_field(poses, relation["object"], "y", relation["y"])
        elif kind == "table_xy":
            _set_field(poses, relation["object"], "x", relation["x"])
            _set_field(poses, relation["object"], "y", relation["y"])
        elif kind == "align_axis":
            continue
        elif kind == "in_same_vertical_line":
            x = _require_field(poses, relation["anchor"], "x")
            for object_id in relation["objects"]:
                if object_id != relation["anchor"]:
                    _set_field(poses, object_id, "x", x)
        elif kind == "in_same_horizontal_line":
            y = _require_field(poses, relation["anchor"], "y")
            for object_id in relation["objects"]:
                if object_id != relation["anchor"]:
                    _set_field(poses, object_id, "y", y)
        elif kind == "evenly_spaced_from_anchor":
            _apply_even_spacing(poses, dims, relation)
        elif kind == "x_offset_from":
            _set_field(
                poses,
                relation["object"],
                "x",
                _require_field(poses, relation["anchor"], "x") + float(relation["dx"]),
            )
        elif kind == "y_offset_from":
            _set_field(
                poses,
                relation["object"],
                "y",
                _require_field(poses, relation["anchor"], "y") + float(relation["dy"]),
            )
        elif kind == "xy_offset_from":
            _set_field(
                poses,
                relation["object"],
                "x",
                _require_field(poses, relation["anchor"], "x") + float(relation["dx"]),
            )
            _set_field(
                poses,
                relation["object"],
                "y",
                _require_field(poses, relation["anchor"], "y") + float(relation["dy"]),
            )
        elif kind == "on_top_of":
            continue
        elif kind == "in_holder":
            holder = relation["holder"]
            _set_field(poses, relation["object"], "x", _require_field(poses, holder, "x"))
            _set_field(poses, relation["object"], "y", _require_field(poses, holder, "y"))
            if poses[relation["object"]]["rotation"] is None:
                _set_field(poses, relation["object"], "rotation", _require_field(poses, holder, "rotation"))
        else:
            raise LayoutDslError("unknown_relation", f"unknown relation type: {kind}")

    return {
        object_id: {
            "x": _require_field(poses, object_id, "x"),
            "y": _require_field(poses, object_id, "y"),
            "rotation": _require_field(poses, object_id, "rotation"),
        }
        for object_id in object_ids
    }


def _layout_objects(scene: Any) -> list[tuple[str, Any]]:
    objects = getattr(scene, "objects", None)
    if not isinstance(objects, dict):
        raise ValueError("scene.objects must be a dict")
    out = []
    for object_id, obj in sorted(objects.items(), key=lambda item: str(item[0])):
        object_id = str(object_id)
        if is_table_object_id(object_id):
            continue
        if getattr(obj, "mask", None) is None:
            continue
        out.append((object_id, obj))
    if not out:
        raise ValueError("scene has no non-table objects with current masks")
    return out


def _ensure_rgb_uint8(image: Any, name: str) -> np.ndarray:
    if image is None:
        raise ValueError(f"{name} is missing")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if arr.dtype.kind == "f" and float(np.nanmax(arr)) <= 1.0 + 1e-6:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"{name} must be HxWx3, got {arr.shape}")
    return arr[..., :3]


def _ensure_mask(mask: Any, shape: tuple[int, int], object_id: str) -> np.ndarray:
    if mask is None:
        raise ValueError(f"{object_id}: mask is missing")
    m = np.asarray(mask).astype(bool)
    if m.ndim == 3:
        m = m[0]
    if m.shape != shape:
        m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not m.any():
        raise ValueError(f"{object_id}: mask is empty")
    return m


def _color_map(n: int) -> list[np.ndarray]:
    colors = []
    for i in range(n):
        hue = int(180 * i / max(1, n))
        color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
        colors.append(color.astype(np.float32))
    return colors


def _object_ids_from_map(object_id_map: dict[str, str] | Iterable[str]) -> list[str]:
    if isinstance(object_id_map, dict):
        return [str(value) for _, value in sorted(object_id_map.items(), key=lambda item: int(item[0]))]
    return [str(value) for value in object_id_map]


def _error_result(
    object_ids: Iterable[str], code: str, message: str, relation_index: int | None
) -> dict[str, Any]:
    return {
        "ok": False,
        "objects": {object_id: {field: UNDEFINED for field in FIELDS} for object_id in object_ids},
        "error": {"code": code, "message": message, "relation_index": relation_index},
    }


def _exact_keys(relation: dict[str, Any], keys: set[str]) -> None:
    extra = set(relation) - keys
    missing = keys - set(relation)
    if not extra and not missing:
        return
    where = f"{relation.get('type')} on {relation.get('object') or relation.get('objects')}"
    expected = ", ".join(sorted(keys))
    if extra:
        raise LayoutDslError(
            "extra_field",
            f"{where}: unexpected fields: {', '.join(sorted(extra))} (allowed fields: {expected})",
        )
    raise LayoutDslError(
        "missing_parameter",
        f"{where}: missing fields: {', '.join(sorted(missing))} (required fields: {expected})",
    )


def _known_object(fields: dict[str, dict[str, bool]], relation: dict[str, Any], name: str) -> str:
    return _known_id(fields, relation.get(name), name)


def _known_id(fields: dict[str, dict[str, bool]] | None, value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise LayoutDslError("missing_parameter", f"{name} is required")
    if fields is not None and value not in fields:
        raise LayoutDslError("unknown_object_id", f"unknown object_id: {value}")
    return value


def _required_str(relation: dict[str, Any], name: str) -> str:
    value = relation.get(name)
    if not isinstance(value, str) or not value:
        raise LayoutDslError("missing_parameter", f"{name} is required")
    return value


def _required_number(relation: dict[str, Any], name: str) -> float:
    value = relation.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LayoutDslError("missing_parameter", f"{name} must be a number")
    return float(value)


def _required_object_list(
    fields: dict[str, dict[str, bool]], relation: dict[str, Any], name: str
) -> list[str]:
    values = relation.get(name)
    if not isinstance(values, list) or not values:
        raise LayoutDslError("missing_parameter", f"{name} must be a non-empty list")
    object_ids = [_known_id(fields, value, name) for value in values]
    if len(set(object_ids)) != len(object_ids):
        raise LayoutDslError("invalid_parameter", f"{name} must not contain duplicates")
    return object_ids


def _require_distinct(left: str, right: str, left_name: str, right_name: str) -> None:
    if left == right:
        raise LayoutDslError("invalid_parameter", f"{left_name} and {right_name} must be different")


def _mesh_dims_norm(
    scene: Any,
    object_ids: list[str],
    table_size_m: tuple[float, float],
) -> dict[str, dict[str, float]]:
    table_x, table_y = float(table_size_m[0]), float(table_size_m[1])
    if table_x <= 0 or table_y <= 0:
        raise ValueError("table_size_m must be positive")
    dims = {}
    for object_id in object_ids:
        obj = scene.objects[object_id]
        mesh = getattr(obj, "any6d_scaled_mesh", None)
        if not isinstance(mesh, dict) or "vertices" not in mesh:
            raise ValueError(f"{object_id}: missing any6d_scaled_mesh.vertices")
        vertices = np.asarray(mesh["vertices"], dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValueError(f"{object_id}: any6d_scaled_mesh.vertices must be Nx3")
        size = vertices[:, :2].max(axis=0) - vertices[:, :2].min(axis=0)
        dims[object_id] = {"width": float(size[0]) / table_x * 2.0, "height": float(size[1]) / table_y * 2.0}
    return dims


def _axis_rotation(relation: dict[str, Any], dim: dict[str, float]) -> float:
    axis = relation["axis"]
    if axis == "any":
        return 0.0
    if axis == "custom":
        return 45.0
    if axis == "delta":
        # No pose estimation here: the preview treats the object's current yaw as
        # 0 and shows the VLM's requested rotation directly. The executed yaw is
        # composed against the real current pose in the pure-VLM Step VD.
        return float(relation["delta_deg"])
    if axis == "horizontal":
        return 0.0 if dim["width"] >= dim["height"] else 90.0
    if axis == "vertical":
        return 90.0 if dim["width"] >= dim["height"] else 0.0
    raise LayoutDslError("invalid_parameter", f"invalid align_axis.axis: {axis}")


def _rotated_size(dim: dict[str, float], rotation_deg: float, axis: str) -> float:
    precomputed_key = f"{axis}_size"
    if precomputed_key in dim:
        return float(dim[precomputed_key])
    theta = math.radians(rotation_deg)
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    x_size = dim["width"] * c + dim["height"] * s
    y_size = dim["width"] * s + dim["height"] * c
    return x_size if axis == "x" else y_size


def _set_field(poses: dict[str, dict[str, float | None]], object_id: str, field: str, value: float) -> None:
    if poses[object_id][field] is not None:
        raise LayoutDslError("over_defined", f"{object_id}.{field} is already defined")
    poses[object_id][field] = float(value)


def _require_field(poses: dict[str, dict[str, float | None]], object_id: str, field: str) -> float:
    value = poses[object_id][field]
    if value is None:
        raise LayoutDslError("anchor_field_missing", f"{object_id}.{field} is undefined")
    return float(value)


def _apply_even_spacing(
    poses: dict[str, dict[str, float | None]],
    dims: dict[str, dict[str, float]],
    relation: dict[str, Any],
) -> None:
    axis = relation["axis"]
    order = relation["order"]
    anchor = relation["anchor"]
    spacing = float(relation["spacing"])
    anchor_index = order.index(anchor)
    values: list[float | None] = [None] * len(order)
    values[anchor_index] = _require_field(poses, anchor, axis)

    def delta(a: str, b: str) -> float:
        if relation["mode"] != "footprint":
            return spacing
        return (
            spacing
            + 0.5 * _rotated_size(dims[a], _require_field(poses, a, "rotation"), axis)
            + 0.5 * _rotated_size(dims[b], _require_field(poses, b, "rotation"), axis)
        )

    for i in range(anchor_index + 1, len(order)):
        values[i] = float(values[i - 1]) + delta(order[i - 1], order[i])
    for i in range(anchor_index - 1, -1, -1):
        values[i] = float(values[i + 1]) - delta(order[i + 1], order[i])
    for object_id, value in zip(order, values):
        if object_id != anchor:
            _set_field(poses, object_id, axis, float(value))


def _draw_topdown_preview(
    path: Path,
    table_size_m: tuple[float, float],
    poses: dict[str, dict[str, float]],
    dims: dict[str, dict[str, float]],
) -> None:
    canvas_w = 1100
    canvas_h = max(1, round(canvas_w * float(table_size_m[1]) / float(table_size_m[0])))
    margin = 90
    image = np.full((canvas_h + 2 * margin, canvas_w + 2 * margin, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (margin, margin), (margin + canvas_w, margin + canvas_h), (0, 0, 0), 2)

    def to_px(x: float, y: float) -> tuple[float, float]:
        return margin + (x + 1.0) * 0.5 * canvas_w, margin + (1.0 - (y + 1.0) * 0.5) * canvas_h

    for object_id in sorted(poses):
        pose = poses[object_id]
        cx, cy = to_px(pose["x"], pose["y"])
        w = dims[object_id]["width"] * 0.5 * canvas_w
        h = dims[object_id]["height"] * 0.5 * canvas_h
        theta = math.radians(pose["rotation"])
        corners = []
        for lx, ly in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            rx = math.cos(theta) * lx - math.sin(theta) * ly
            ry = math.sin(theta) * lx + math.cos(theta) * ly
            corners.append((round(cx + rx), round(cy - ry)))
        cv2.polylines(image, [np.asarray(corners, dtype=np.int32)], True, (0, 0, 0), 2, cv2.LINE_AA)
        scale = 0.45
        (tw, th), _ = cv2.getTextSize(object_id, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.putText(
            image,
            object_id,
            (round(cx - tw / 2), round(cy + th / 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(path), image)


def build_repair_prompt(
    base_prompt: str,
    previous_response: str,
    validation: dict[str, Any],
    constraints: list | None,
) -> str:
    """Re-ask with the rejected attempt and a structured account of what broke.

    The VLM API is single-turn here, so the repair prompt is assembled by hand:
    the original task, the exact text that was rejected, and the validator's
    verdict. The offending constraint is quoted back because the validator
    reports an index, and an index alone is not something a model can act on
    without re-deriving its own output.
    """
    error = validation.get("error") or {}
    index = error.get("relation_index")
    offending = ""
    if isinstance(constraints, list) and isinstance(index, int) and 0 <= index < len(constraints):
        offending = (
            f"\nThe rejected constraint (index {index}) was:\n"
            f"{json.dumps(constraints[index], ensure_ascii=False, indent=2)}\n"
        )

    field_status = json.dumps(validation.get("objects", {}), ensure_ascii=False, indent=2)
    return (
        f"{base_prompt}\n\n"
        "---\n\n"
        "## Your previous attempt was REJECTED\n\n"
        "You produced this:\n\n"
        f"{previous_response.strip()}\n\n"
        "The validator rejected it:\n\n"
        f"- error code: {error.get('code', 'unknown')}\n"
        f"- message: {error.get('message', validation)}\n"
        f"- failing constraint index: {index}\n"
        f"{offending}\n"
        "Field status when validation stopped "
        "(`ok` = written exactly once so far, `undefined` = not yet written; "
        "note that validation stops at the first error, so fields after it were never reached):\n\n"
        f"{field_status}\n\n"
        "Fix the specific problem above and return the FULL corrected DSL. Re-check every object: "
        "x, y and yaw must each be written exactly once, every anchor field must be written before it "
        "is read, and same-line / evenly-spaced groups must not mix an on_top_of object with its support.\n\n"
        "Return only the final JSON object with the top-level key constraints."
    )
