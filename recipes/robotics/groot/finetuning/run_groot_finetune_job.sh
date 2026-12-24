#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/groot-video-libs:$r/compat:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export XDG_CACHE_HOME="$r/cache" WANDB_MODE=disabled WANDB_DISABLED=true
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'if [[ "$TMPDIR" == /tmp/physical-ai-policies-spikes-* ]]; then rm -rf -- "$TMPDIR"; fi' EXIT
export MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST
unset HF_TOKEN
rocm-smi --showuse --showpids
"$r/envs/groot/bin/python" "$r/project/recipes/robotics/groot/finetuning/groot_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/groot-finetune"
