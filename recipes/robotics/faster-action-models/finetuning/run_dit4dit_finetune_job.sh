#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1"; m="$2"; d="$3"; assets="$4"
export LD_LIBRARY_PATH="$r/runtimes/dit4dit-video-libs:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN ACCELERATE_USE_DEEPSPEED ACCELERATE_USE_FSDP ACCELERATE_MIXED_PRECISION RANK LOCAL_RANK WORLD_SIZE
export PYTHONPATH="$r/sources/faster-action-models/DiT4DiT:${PYTHONPATH:-}"
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false TORCH_COMPILE_DISABLE=1
export DS_BUILD_OPS=0 MAX_JOBS=8 MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST
export TORCH_EXTENSIONS_DIR="$r/cache/dit4dit-training-extensions" TRITON_CACHE_DIR="$r/cache/dit4dit-training-triton"
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'case "$TMPDIR" in /tmp/physical-ai-policies-spikes-*) rm -rf -- "$TMPDIR";; esac' EXIT
cd "$r/sources/faster-action-models/DiT4DiT"
"$r/envs/dit4dit-training/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 "$r/project/recipes/robotics/faster-action-models/finetuning/dit4dit_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --asset-root "$assets" --output "$r/artifacts/$RUN_ID/dit4dit-finetune"
