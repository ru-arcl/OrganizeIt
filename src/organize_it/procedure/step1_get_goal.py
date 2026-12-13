"""
Step 1: Get goal image. Input: current.png. Output: goal.png, plan.txt, objects.txt.
"""

from pathlib import Path
from typing import Optional

from PIL import Image

from organize_it.modules.goal_image_generation import generate_goal_image

from .base import Procedure
from .utils import files_exist, require_files


def _is_real_goal_image(path: Path) -> bool:
    """True iff ``path`` is a non-empty, decodable image.

    Step 2's ``_bootstrap_step2_inputs`` touches an EMPTY ``goal.png``
    placeholder so SAM3 can start in parallel with Step 1's VLM. A bare
    existence check therefore lets Step 1's ``is_finished`` win the race
    against its own ``run()`` and skip goal generation entirely, leaving the
    0-byte placeholder for ``goal_matching`` to choke on. Require a real image.
    """
    try:
        if path.stat().st_size == 0:
            return False
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def _find_reference_image(folder: Path) -> Optional[Path]:
    for name in ("reference.png", "reference.jpg"):
        cand = folder / name
        if cand.exists():
            return cand
    return None


def _load_user_prompt(folder: Path) -> Optional[str]:
    prompt_path = folder / "user_prompt.txt"
    if not prompt_path.exists():
        return None
    text = prompt_path.read_text(encoding="utf-8").strip()
    return text or None


class Step1GetGoal(Procedure):
    """Input: current.png. Output: goal.png, plan.txt, objects.txt. Optional: reference.png/jpg, user_prompt.txt."""

    def ready_to_start(self, folder: Path) -> bool:
        return folder.is_dir() and files_exist(folder, ["current.png"])

    def is_finished(self, folder: Path) -> bool:
        if not files_exist(folder, ["goal.png", "plan.txt", "objects.txt"]):
            return False
        # Empty plan.txt / objects.txt are bootstrap placeholders too; a real
        # Step 1 writes all three together at the end of run().
        if (folder / "plan.txt").stat().st_size == 0:
            return False
        if (folder / "objects.txt").stat().st_size == 0:
            return False
        return _is_real_goal_image(folder / "goal.png")

    def run(self, folder: Path) -> None:
        require_files(folder, ["current.png"])
        print("[Step 1] 子步骤: 读取可选输入(reference/user_prompt)...")
        reference_path = _find_reference_image(folder)
        user_prompt = _load_user_prompt(folder)
        print(
            f"[Step 1] 子步骤: 调用 goal_image_generation "
            f"(reference={'yes' if reference_path else 'no'}, user_prompt={'yes' if user_prompt else 'no'})..."
        )
        generate_goal_image(
            rgb_image=str(folder / "current.png"),
            user_prompt=user_prompt,
            reference_image=str(reference_path) if reference_path else None,
            output_path=str(folder),
        )
        print("[Step 1] 子步骤: 生成完成(goal.png/plan.txt/objects.txt).")
