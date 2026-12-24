#!/usr/bin/env bash
set -euo pipefail
work_root="$1"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 -m venv "$work_root/envs/openpi"
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
model_site=$("$work_root/envs/openpi/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
"$work_root/envs/openpi/bin/pip" install -c "$work_root/torch-constraints.txt" \
    jax==0.5.3 jaxlib==0.5.3 flax==0.10.2 orbax-checkpoint==0.11.13 \
    ml-dtypes==0.4.1 tensorstore==0.1.74 transformers==4.53.2 numpy==1.26.4 \
    beartype==0.19.0 jaxtyping==0.2.36 chex==0.1.90 ml-collections==1.0.0 \
    equinox==0.11.12 augmax==0.3.4 numpydantic==1.7.0 \
    dm-tree einops etils gcsfs opencv-python-headless pillow sentencepiece \
    tqdm-loggable tyro wandb rich polars websockets==16.0 msgpack safetensors
"$work_root/envs/openpi/bin/pip" install --no-deps -e "$work_root/sources/openpi" -e "$work_root/sources/openpi/packages/openpi-client"
# Install publisher patches only in this dedicated model environment.
cp -r "$work_root/sources/openpi/src/openpi/models_pytorch/transformers_replace/"* "$model_site/transformers/"
"$work_root/envs/openpi/bin/pip" freeze > "$work_root/artifacts/openpi-serving-freeze.txt"
