#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$r/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE MPLBACKEND=Agg MPLCONFIGDIR="$r/runtimes/unidrive-matplotlib"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export XDG_CACHE_HOME="$r/cache" TMPDIR="$r/tmp"
unset HF_TOKEN
cache_root="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
umask 077
export MIOPEN_USER_DB_PATH="$cache_root/db"
export MIOPEN_CUSTOM_CACHE_DIR="$cache_root/kernels"
trap 'if [[ "$cache_root" == /tmp/physical-ai-policies-spikes-* ]]; then rm -rf -- "$cache_root"; fi' EXIT
export MIOPEN_FIND_MODE=FAST MIOPEN_DISABLE_CACHE=1 MIOPEN_ENABLE_LOGGING_CMD=1
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
rocm-smi --showuse --showpids
"$r/envs/unidrive-torch25/bin/python" "$r/project/recipes/driving/unidrivevla/serving/unidrive_serve.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/unidrive-serving"
