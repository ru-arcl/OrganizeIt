#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
CUDA_HOME=$(uv run --no-project --python 3.11 src/organize_it/config.py)
export CUDA_HOME
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]] || ! "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.8,'; then
    echo "Set cuda_home in config.toml to a CUDA 12.8 Toolkit root with bin/nvcc." >&2
    exit 1
fi
include="$CUDA_HOME/include"
lib="$CUDA_HOME/lib64"
if [[ -d "$CUDA_HOME/targets/x86_64-linux" ]]; then
    include="$CUDA_HOME/targets/x86_64-linux/include"
    lib="$CUDA_HOME/targets/x86_64-linux/lib"
fi
for file in "$include/cuda.h" "$include/cuda_runtime.h" "$lib/libcudart.so"; do
    if [[ ! -f "$file" ]]; then
        echo "Incomplete CUDA Toolkit at cuda_home. Missing $file" >&2
        exit 1
    fi
done
export CPATH="$include" LIBRARY_PATH="$lib"
export PATH="$CUDA_HOME/bin:$PATH" FORCE_CUDA=1 MAX_JOBS=8

mkdir -p third_party
checkout() {
    local dst="third_party/$2"
    git clone --filter=blob:none "https://github.com/$1" "$dst"
    git -C "$dst" checkout -q "$3"
}
checkout facebookresearch/sam3.git sam3 757bbb0
checkout ByteDance-Seed/Depth-Anything-3.git Depth-Anything-3 2c21ea8
checkout GreatenAnoymous/RGBTrack RGBTrack 23e43f8
checkout TRI-ML/recgen.git recgen 02d0aca
checkout thodan/bop_toolkit bop_toolkit de5451f
git -C third_party/sam3 apply "$root/patches/sam3_batch_text_prompts.patch"
git -C third_party/RGBTrack apply --unidiff-zero "$root/patches/rgbtrack_fixes.patch"

uv venv --python 3.11 .venv
py="$root/.venv/bin/python"
install_deps() { uv pip install --python "$py" "$@"; }
install_deps torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
export TORCH_CUDA_ARCH_LIST
TORCH_CUDA_ARCH_LIST=$("$py" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))')
install_deps --no-deps -r requirements.txt
install_deps --no-deps -e third_party/sam3 -e third_party/Depth-Anything-3 -e third_party/recgen
install_deps --no-deps --no-build-isolation \
    git+https://github.com/NVlabs/nvdiffrast@v0.4.0 \
    git+https://github.com/facebookresearch/pytorch3d@v0.7.9
cpp=third_party/RGBTrack/mycpp
cmake -S "$cpp" -B "$cpp/build" -DPYTHON_EXECUTABLE="$py" \
    -Dpybind11_DIR="$("$py" -c 'import pybind11; print(pybind11.get_cmake_dir())')"
cmake --build "$cpp/build" -j "$MAX_JOBS"
"$py" -c 'from sam3.model.sam3_image_processor import Sam3Processor; assert hasattr(Sam3Processor, "set_text_prompts"); import sys; assert "decord" not in sys.modules; import recgen_inference, depth_anything_3, sapien, nvdiffrast.torch, pytorch3d'
