#!/usr/bin/env bash
# Octo compatibility candidate using the ROCm JAX 0.4.35 line documented by AMD.
set -euo pipefail
work_root="$1"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 -m venv "$work_root/envs/octo"
"$work_root/envs/octo/bin/pip" install \
    jax==0.4.35 jaxlib==0.4.35 jax-rocm60-pjrt==0.4.35 jax-rocm60-plugin==0.4.35 flax==0.8.5 orbax-checkpoint==0.6.4 \
    numpy==1.26.4 ml-dtypes==0.4.1 optax==0.2.3 chex==0.1.87 \
    tensorflow==2.18.0 tensorflow-probability==0.25.0 tensorflow-text==2.18.1 \
    tensorflow-datasets==4.9.9 tensorflow-metadata==1.16.1 pyarrow==18.1.0 distrax==0.1.5 transformers==4.46.3 \
    ml-collections==0.1.1 einops==0.8.1 imageio==2.37.0 \
    websockets==16.0 msgpack sentencepiece scipy tqdm gymnasium huggingface-hub==0.36.2
"$work_root/envs/octo/bin/pip" install --no-deps tf-keras==2.18.0 \
    'dlimp @ git+https://github.com/kvablack/dlimp@5edaa4691567873d495633f2708982b42edf1972' \
    -e "$work_root/sources/octo"
"$work_root/envs/octo/bin/pip" freeze > "$work_root/artifacts/octo-serving-freeze.txt"

JAX_PLATFORMS=cpu TF_CPP_MIN_LOG_LEVEL=3 "$work_root/envs/octo/bin/python" -c 'import jax; jax.random.KeyArray = jax.Array; from octo.model.octo_model import OctoModel; print("OCTO_IMPORT_OK")'
