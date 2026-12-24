#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3";assets="$4"
export LD_LIBRARY_PATH="$r/runtimes/fastwam-video-libs:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export FASTWAM_COMPILE=0 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_DATASETS_CACHE="$d/huggingface/datasets" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export XDG_CACHE_HOME="$r/cache" TORCH_HOME="$r/cache/torch" TORCH_EXTENSIONS_DIR="$r/cache/torch-extensions/fastwam-training"
export MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST WANDB_MODE=disabled
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'if [[ "$TMPDIR" == /tmp/physical-ai-policies-spikes-* ]]; then rm -rf -- "$TMPDIR"; fi' EXIT
unset HF_TOKEN ACCELERATE_USE_DEEPSPEED ACCELERATE_USE_FSDP ACCELERATE_MIXED_PRECISION LOCAL_RANK RANK WORLD_SIZE
rocm-smi --showuse --showpids
"$r/envs/fastwam-training/bin/python" "$r/project/recipes/robotics/faster-action-models/finetuning/fastwam_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --asset-root "$assets" --output "$r/artifacts/$RUN_ID/fastwam-finetune"
