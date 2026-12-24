#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'case "$TMPDIR" in /tmp/physical-ai-policies-spikes-*) rm -rf -- "$TMPDIR";; esac' EXIT
"$r/envs/simlingo-training310/bin/python" "$r/project/recipes/driving/simlingo/finetuning/simlingo_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/simlingo-finetune"
