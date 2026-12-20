#!/usr/bin/env bash
# Run inside a fresh Python 3.8 environment from this checkout.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.3}"
export PATH="$CUDA_HOME/bin:$PATH"
python -c 'import platform,sys
if sys.version_info[:2] != (3,8) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("Expected Python 3.8 on Linux x86_64")'
nvcc --version | grep 'release 11.3'
commit=$(python -c 'import prepare; print(prepare.SVIT)')
if [[ ! -e SViT ]]; then
    git clone https://github.com/uzh-rpg/svit.git SViT
    git -C SViT checkout --detach "$commit"
fi
if [[ "$(git -C SViT rev-parse HEAD)" != "$commit" ]]; then
    echo "Expected SViT at $commit. Existing checkout left unchanged." >&2
    exit 1
fi
git -C SViT diff --exit-code HEAD -- >/dev/null || { echo 'Use a clean SViT source tree.' >&2; exit 1; }
python -m pip install pip==23.3.2 setuptools==59.5.0 wheel==0.38.4 ninja==1.11.1.1
python -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 \
    --extra-index-url https://download.pytorch.org/whl/cu113
python -c 'import torch
if not torch.cuda.is_available():
    raise SystemExit("Expose a CUDA device before building SViT ops")'
python -m pip install numpy==1.23.5 opencv-python-headless==4.8.1.78 scipy==1.10.1 \
    matplotlib==3.7.5 pycocotools==2.0.7 yapf==0.40.1
python -m pip install mmcv-full==1.7.0 --only-binary mmcv-full \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
python -m pip install -r requirements.txt
python -m pip check
(
    cd SViT/ops
    python setup.py build_ext --inplace
)
export PYTHONPATH="$PWD/SViT:$PWD/SViT/ops${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, MultiScaleDeformableAttention, mmcv.ops, detector, train, diagnostics, benchmark_post_train_fp32
print("SViT imports passed on", torch.cuda.get_device_name(0))'
python -m unittest -v
