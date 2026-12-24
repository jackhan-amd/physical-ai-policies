#!/usr/bin/env bash
set -euo pipefail
work_root="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 -m venv "$work_root/envs/alpamayo-full"
python="$work_root/envs/alpamayo-full/bin/python"
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
model_site=$("$python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
"$python" -m pip install -c "$work_root/torch-constraints.txt" \
    transformers==4.57.1 accelerate==1.12.0 physical-ai-av==0.2.0 \
    numpy==2.2.6 pandas==2.3.3 pillow==12.0.0 scipy==1.16.3 av==16.0.1 \
    einops==0.8.1 hydra-core==1.3.2 hydra-colorlog==1.2.0 matplotlib==3.10.8 \
    mediapy==1.2.4 seaborn==0.13.2 websockets==16.0 msgpack==1.1.1 msgpack-numpy==0.4.8
"$python" -m pip install --no-deps -e "$work_root/sources/alpamayo1.5" -e "$work_root/sources/alpamayo2"
"$python" -c 'from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5; from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super; print("NATIVE_MODELS_IMPORT_OK")'
"$python" -m pip freeze > "$work_root/artifacts/alpamayo-full-freeze.txt"
