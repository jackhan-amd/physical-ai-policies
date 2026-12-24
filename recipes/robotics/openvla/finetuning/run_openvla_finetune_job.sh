#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN RANK LOCAL_RANK WORLD_SIZE
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=2
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=8
export MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'case "$TMPDIR" in /tmp/physical-ai-policies-spikes-*) rm -rf -- "$TMPDIR";; esac' EXIT
cd "$r/sources/openvla"
"$r/envs/openvla-training310/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 "$r/project/recipes/robotics/openvla/finetuning/openvla_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/openvla-finetune"
