"""Local settings shared by the installer, CLI and workbench."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / "config.toml"
if not config_path.is_file():
    raise FileNotFoundError("Copy config.example.toml to config.toml and fill in all fields.")
with config_path.open("rb") as file:
    CONFIG = tomllib.load(file)

required = ("dataset_path", "cuda_home", "openai_base_url", "openai_api_key", "openai_model", "openai_image_model")
missing = [key for key in required if not isinstance(CONFIG.get(key), str) or not CONFIG[key].strip()]
if missing:
    raise ValueError(f"Fill in these fields in config.toml: {', '.join(missing)}")

DATASET_ROOT = (ROOT / Path(CONFIG["dataset_path"]).expanduser()).resolve()
CUDA_HOME = (ROOT / Path(CONFIG["cuda_home"]).expanduser()).resolve()

if __name__ == "__main__":
    print(CUDA_HOME)
