#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export TMPDIR="$r/tmp" XDG_CACHE_HOME="$r/cache"
unset HF_TOKEN
export LOCAL_RUNTIME_ROOT="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$LOCAL_RUNTIME_ROOT"
trap 'if [[ "$LOCAL_RUNTIME_ROOT" == /tmp/physical-ai-policies-spikes-* ]]; then rm -rf -- "$LOCAL_RUNTIME_ROOT"; fi' EXIT
rocm-smi --showuse --showpids
"$r/envs/opendrivevla/bin/python" "$r/project/recipes/driving/opendrivevla/serving/opendrive_serve.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/opendrive-serving"
