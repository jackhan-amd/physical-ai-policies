#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3";assets="$4"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export FASTWAM_COMPILE=0 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export TOKENIZERS_PARALLELISM=false MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST TMPDIR="$r/tmp"
unset HF_TOKEN
rocm-smi --showuse --showpids
"$r/envs/fastwam-training/bin/python" "$r/project/recipes/robotics/faster-action-models/finetuning/fastwam_text_cache.py" --work-root "$r" --models-root "$m" --data-root "$d" --asset-root "$assets" --output "$r/artifacts/$RUN_ID/fastwam-text-cache"
