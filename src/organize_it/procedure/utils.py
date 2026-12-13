"""
Shared helpers for procedure steps: file checks and ta_real_scene loading/flag checks.
"""

from pathlib import Path
from typing import List, Optional

from organize_it.modules.utils import TA_Real_Scene, load_ta_real_scene


def require_files(folder: Path, files: List[str]) -> None:
    """Raise FileNotFoundError if any folder/f is missing; message lists missing items."""
    missing = [f for f in files if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files in {folder}: {missing}")


def files_exist(folder: Path, files: List[str]) -> bool:
    """True iff every folder/f exists."""
    return all((folder / f).exists() for f in files)


def load_ta_real_scene_if_exists(
    folder: Path,
    pkl_name: str = "ta_real_scene.pkl",
) -> Optional[TA_Real_Scene]:
    """Load and return scene from folder/pkl_name if file exists; else None. No exception except deserialization."""
    path = folder / pkl_name
    if not path.exists():
        return None
    return load_ta_real_scene(str(path))
