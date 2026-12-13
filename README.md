# OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements

[![arXiv: 2612.04581](https://img.shields.io/badge/arXiv-2612.04581-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.04581)
[![Project Page](https://img.shields.io/badge/Project-Page-blue?logo=googlechrome&logoColor=white)](https://ru-arcl.github.io/OrganizeIt/)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**AAAI 2027** · [Citation](#citation)

Run a tabletop organization task from OrganizeIt-Dataset in SAPIEN and save a teleport video. The pipeline runs the local models sequentially on one GPU. Planning and goal image editing call the model provider in `config.toml`.

**Simulation only.** The pipeline reads object masks for the current scene from the dataset’s ground-truth instance map. SAM3 segments the tabletop and generated goal image. RecGen reconstructs object meshes, Depth Anything 3 estimates goal depth, and RGBTrack estimates target poses. The planner optimizes the layout and orders the simulated moves. No physical robot or worker services are needed.

## Install

Tested on Linux x86-64 with an RTX 5090, CUDA 12.8, Python 3.11 and PyTorch 2.8. Install Git, uv, a C++ compiler, CMake, the CUDA 12.8 Toolkit, NVIDIA Vulkan and EGL support, Boost System, Boost Program Options and Eigen3 headers.

In a fresh checkout, create your private configuration file once.

```bash
install -m 600 config.example.toml config.toml
```

Fill in all six fields in `config.toml` before installing. The template leaves them blank. Replace the example paths, endpoint and placeholders below with your own values. Keep this file private.

```toml
dataset_path = "data/OrganizeIt-Dataset"
cuda_home = "/usr/local/cuda-12.8"
openai_base_url = "https://api.openai.com/v1"
openai_api_key = "<your API key>"
openai_model = "<your vision model>"
openai_image_model = "<your image editing model>"
```

Set `cuda_home` to the Toolkit directory containing `bin/nvcc`. A Conda environment with the full Toolkit also works if its headers and libraries are under `targets/x86_64-linux/`. Both paths resolve relative to the directory containing `config.toml` unless absolute.

The provider must support the Responses API with images and the image edits API. Running a scene sends the instruction, observation and intermediate images to that provider and may incur charges. Model responses can vary between runs.

Run the installer. It checks the configuration, CUDA compiler version, headers and runtime library before cloning dependencies, then uses uv to create `.venv` with Python 3.11.

```bash
bash install.sh
```

The installer pins third-party revisions and builds RGBTrack's extension for the installed GPU. It uses the inference package set in `requirements.txt`. Upstream dependency metadata differs from this set. SAM3 declares NumPy 1.26.0 and the tested environment uses 1.26.4. Depth Anything 3 also declares FastAPI, Uvicorn, pre-commit and xFormers, which are unused on this inference path. These five differences appear in `uv pip check`.

## Weights and data

1. Obtain access to [SAM3](https://huggingface.co/facebook/sam3) and authenticate with `.venv/bin/hf auth login`. Allow downloads for SAM3, [RecGen](https://huggingface.co/TRI-ML/RecGen), [DA3Metric](https://huggingface.co/depth-anything/DA3METRIC-LARGE) and DINOv2 on the first run.
2. Place the [FoundationPose weights](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) under `third_party/RGBTrack/weights/`. The refiner folder `2023-10-28-18-33-37` and scorer folder `2024-01-11-20-02-45` must each contain `config.yml` and `model_best.pth`.

### OrganizeIt-Dataset

From the project root, download the single archive from Hugging Face, extract it and verify the files. Allow 32 GiB of free space for the archive and extracted data. The depth files use Python pickle, so only load trusted data.

```bash
.venv/bin/hf download JunshanHuang/OrganizeIt-Dataset OrganizeIt-Dataset.tar.gz --repo-type dataset --local-dir data
tar -xzf data/OrganizeIt-Dataset.tar.gz -C data
(cd data/OrganizeIt-Dataset && sha256sum --check --quiet SHA256SUMS)
```

Set `dataset_path` to the extracted `OrganizeIt-Dataset` directory. It must contain both `metadata/scene_index.csv` and `organize_it_dataset/`. The index is also available separately on Hugging Face for browsing.

```text
data/OrganizeIt-Dataset/
    metadata/scene_index.csv
    organize_it_dataset/oi_0000/
    asset_library/                 # catalog.json, assets.json, assets/ and sources/
    assets/textures/table/
    calibration/
    validation/
    SHA256SUMS
```

Both the CLI and the workbench use the unique `id` column from `metadata/scene_index.csv` to select one of 1,000 tasks (`oi_0000` through `oi_0999`). A task’s internal `scene_id` can repeat.

## Run a task

```bash
.venv/bin/python run.py oi_0000
```

You can also pass the full path of an indexed task folder. To run several tasks in order, use

```bash
set -e
for id in oi_0000 oi_0001 oi_0002; do
    .venv/bin/python run.py "$id"
done
```

The pipeline reads the Messy RGB-D observation, camera calibration, tabletop geometry and `user_prompt.txt`. It joins instance IDs in `current_pybullet_segmentation.npy` to `extract_meta.json`, then uses `item_id` to find the corresponding object in `scene.json` and its slot in `messy.json`. This distinguishes repeated copies of the same asset. The generated goal comes from the input and instruction. The Human Tidy files `reference_goal.png` and `tidy.json` are reserved for evaluation.

## Local workbench

Run `.venv/bin/python app.py` and open `http://127.0.0.1:5050/`. For a remote machine, forward port 5050 over SSH. Keep the workbench on loopback. Anyone with access can read the run log and start model requests.

Select a scene or open a task directly with `http://127.0.0.1:5050/?scene=oi_0000`. Restart the workbench after changing `config.toml`. Review the instruction and press **Start simulation**. Each run uses a new folder. Editing the instruction leaves the dataset unchanged. The local server starts one simulation process at a time. Keep the server running while the simulation owns the GPU.

The six columns show the input, plan and goal, instance masks, per-object RecGen and RGBTrack progress, layout and moves, and the resulting video and final image. Scroll horizontally or use the module buttons to jump between columns. Click an image to enlarge it. **Stages** shows when each of the 14 stages finished relative to the start. **Run log** displays the simulation output. When refinement is needed, the video panel lets you switch between the two recordings.

The browser checks progress once a second. Refreshing reconnects to the running scene. The workbench reads each scene’s most recent run, including failures. Correct the reported error before starting again.

## Inspect a run

Each invocation creates a new directory under `output/YYMMDD-HHMMSS-oi_NNNN/`. The source scene stays unchanged.

| Output | Meaning |
| --- | --- |
| `progress.json`, `run.log` | Timing and progress snapshot, plus console output for runs started in the browser |
| `current_segmentation.png`, `goal_segmentation.png` | GT object IDs over the observation and SAM3 masks over the goal |
| `step_J_layout_optimization/optimized_topdown.png` | Overhead view of the optimized layout |
| `plan.txt`, `goal.png`, `layout_dsl.json` | Generated plan, goal and layout constraints |
| `teleport.mp4`, `our_result.png` | Placement video and final view from the dataset camera |
| `teleport_and_refine.mp4`, `our_result_after_fix.png` | Additional outputs when refinement is needed |
| `steps/`, `teleport_verification.json`, `RESULT_VERIFIED` | Recorded actions, geometric checks and video SHA-256 |

Verification checks clearance for lifting the moved object or group and consistency of object IDs between the final and last recorded states. It does not measure instruction satisfaction, prove real grasp feasibility or require matching a specific generated goal. Inspect the result alongside the goal image.

## Sources

The local simulator uses the OrganizeIt scene and asset loaders. The installer fetches SAM3, Depth Anything 3, RecGen, RGBTrack, BOP Toolkit, PyTorch3D and nvdiffrast from their upstream repositories. See `install.sh` for revisions and `patches/` for the SAM3 text batching, lazy video imports and RGBTrack changes.

## License

The original OrganizeIt code and documentation are released under the [MIT License](LICENSE).

Third-party code and model weights retain their own terms. In particular, RGBTrack restricts use to non-commercial research or evaluation. See [Third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering the SAM3 and RGBTrack patches.

[OrganizeIt-Dataset](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset/blob/main/LICENSE) is licensed separately. Its original annotations, prompts and scene arrangements are available under CC BY 4.0. Models and textures retain their upstream licenses.

## Citation

If you use OrganizeIt or its dataset in your research, please cite our paper.

```bibtex
@inproceedings{huang2027organizeit,
  title     = {{OrganizeIt}: Compiling Generated Images into Tidy Tabletop Arrangements},
  author    = {Huang, Junshan and Ke, Xiyu and Li, Jintong and Liu, Litao and
               Zhang, Duo and Yu, Jingjin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2612.04581},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url       = {https://arxiv.org/abs/2612.04581}
}
```
