#!/usr/bin/env bash
set -euo pipefail
work_root="$1"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 -m venv "$work_root/envs/openvla"
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
model_site=$("$work_root/envs/openvla/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
"$work_root/envs/openvla/bin/pip" install -c "$work_root/torch-constraints.txt" \
    transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 accelerate==0.30.1 \
    draccus==0.8.0 'huggingface-hub==0.36.2' numpy==1.26.4 sentencepiece==0.2.0 \
    uvicorn fastapi json-numpy requests safetensors
"$work_root/envs/openvla/bin/pip" freeze > "$work_root/artifacts/openvla-serving-freeze.txt"
