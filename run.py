"""Run one OrganizeIt simulation from the released dataset."""

import csv
import gc
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["SPCONV_ALGO"] = "native"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from organize_it import progress
from organize_it.config import DATASET_ROOT

INPUTS = (
    "current.png",
    "current_depth.pkl",
    "current_intrinsics.yaml",
    "current_extrinsics.yaml",
    "current_pybullet_segmentation.npy",
    "extract_meta.json",
    "messy.json",
    "scene.json",
    "tabletop_area.json",
    "user_prompt.txt",
)


def load_scenes() -> dict[str, Path]:
    with (DATASET_ROOT / "metadata/scene_index.csv").open(encoding="utf-8-sig", newline="") as file:
        ids = [row["id"] for row in csv.DictReader(file)]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique task IDs in metadata/scene_index.csv")
    return {name: DATASET_ROOT / "organize_it_dataset" / name for name in ids}


def output_path(scene: Path) -> Path:
    return ROOT / "output" / f"{datetime.now():%y%m%d-%H%M%S}-{scene.name}"


def run(scene: Path, output: Path, prompt: str) -> None:
    progress.start(output, prompt)
    try:
        _simulate(scene, output, prompt)
    except Exception as error:
        progress.update(state="error", error=f"{type(error).__name__}: {error}")
        raise
    progress.update(state="done", stage="Verified", ready="result")


def _simulate(scene: Path, output: Path, prompt: str) -> None:
    for name in INPUTS:
        if not (scene / name).is_file():
            raise FileNotFoundError(scene / name)
    if not prompt.strip():
        raise ValueError("Empty instruction")
    for name in ("asset_library/catalog.json", "asset_library/assets.json"):
        if not (DATASET_ROOT / name).is_file():
            raise FileNotFoundError(DATASET_ROOT / name)
    for model in ("2023-10-28-18-33-37", "2024-01-11-20-02-45"):
        for name in ("config.yml", "model_best.pth"):
            path = ROOT / "third_party/RGBTrack/weights" / model / name
            if not path.is_file():
                raise FileNotFoundError(path)
    print(f"Writing results to {output}", flush=True)
    tempfile.tempdir = str(output)
    for name in INPUTS:
        if name != "user_prompt.txt":
            shutil.copyfile(scene / name, output / name)
    (output / "user_prompt.txt").write_text(prompt + "\n")

    import torch
    from organize_it.streamline_v2 import steps

    stages = (
        ("goalObjects", "Planning the arrangement", steps.StepAGoalImageGeneration),
        ("gt", "Reading GT masks & segmenting the table", steps.StepBCurrentPerception),
        ("recgen", "Reconstructing objects", steps.StepCRecGen),
        ("constraints", "Inferring spatial constraints", steps.StepDVlmDslConstruction),
        ("masks", "Segmenting the goal", steps.StepEGoalPerception),
        ("preview", "Building layout preview", steps.StepFPre1LayoutPreview),
        ("depth", "Estimating goal depth", steps.StepGGoalDepthMatching),
        ("matching", "Matching instances", steps.StepFReferenceMaskAssignment),
        ("se3", "Detecting pose constraints", steps.StepAfterFSe3Detection),
        ("rgbtrack", "Registering target poses", steps.StepHRgbTrackPrePose),
        ("support", "Analyzing object support", steps.StepIPre0CurrentSupportGraph),
        ("poses", "Fitting poses", steps.StepIRenderFixDofFilling),
        ("layout", "Optimizing layout", steps.StepJLayoutOptimization),
        ("teleport", "Planning moves", steps.StepP1Teleport),
    )
    progress.update(stages=[(key, label) for key, label, _ in stages])
    for index, (key, label, stage) in enumerate(stages, 1):
        progress.update(stage=label, index=index, total=len(stages), key=key)
        step = stage()
        print(f"Running {stage.__name__}", flush=True)
        if not step.ready_to_start(output):
            raise RuntimeError(f"{stage.__name__} missing inputs")
        step.run(output)
        if not step.is_finished(output):
            raise RuntimeError(f"{stage.__name__} incomplete")
        progress.update(ready=key)
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Verified {output / 'teleport.mp4'}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python run.py oi_0000")
    arg = Path(sys.argv[1])
    scene = load_scenes().get(arg.name)
    if scene is None or (arg.parent != Path(".") and arg.resolve() != scene.resolve()):
        raise SystemExit(f"Unknown task {arg} in {DATASET_ROOT}")
    output = output_path(scene)
    output.mkdir(parents=True)
    run(scene, output, (scene / "user_prompt.txt").read_text().strip())
