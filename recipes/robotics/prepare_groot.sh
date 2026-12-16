#!/usr/bin/env bash
set -euo pipefail
work_root="$1"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp" DS_BUILD_OPS=0
python3.12 -m venv "$work_root/envs/groot"
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
model_site=$("$work_root/envs/groot/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
"$work_root/envs/groot/bin/pip" install -c "$work_root/torch-constraints.txt" \
    transformers==4.57.3 numpy==1.26.4 diffusers==0.35.1 peft==0.17.1 \
    tyro==0.9.17 pyzmq==27.0.2 msgpack==1.1.1 msgpack-numpy==0.4.8 \
    albumentations==1.4.18 pandas==2.2.3 einops==0.8.1 omegaconf==2.3.0 \
    scipy==1.15.3 dm-tree==0.1.9 av==15.1.0 decord==0.6.0 \
    sentencepiece==0.2.0 datasets==3.6.0 accelerate==1.12.0 pydantic==2.12.5 \
    safetensors huggingface-hub==0.36.2 rich matplotlib termcolor hydra-core
"$work_root/envs/groot/bin/pip" freeze > "$work_root/artifacts/groot-serving-freeze.txt"
