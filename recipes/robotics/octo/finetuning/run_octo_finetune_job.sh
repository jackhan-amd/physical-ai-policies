#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
work_root="$1"; models_root="$2"; data_root="$3"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=4
export PYTHONUNBUFFERED=1 HF_HOME="$models_root/huggingface" HF_HUB_CACHE="$models_root/huggingface/hub"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token" HF_HUB_DISABLE_PROGRESS_BARS=1
unset HF_TOKEN
export XDG_CACHE_HOME="$work_root/cache" TMPDIR="$work_root/tmp" WANDB_MODE=offline
export LD_LIBRARY_PATH="$work_root/compat:${LD_LIBRARY_PATH:-}" LLVM_PATH="$ROCM_PATH/llvm"
rocm-smi --showuse --showpids
"$work_root/envs/octo/bin/python" "$work_root/project/recipes/robotics/octo/finetuning/octo_finetune_smoke.py" \
    --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" \
    --output "$work_root/artifacts/$RUN_ID/octo-finetune" \
    --checkpoint-output "$models_root/smoke-checkpoints/$RUN_ID/octo-aloha"
