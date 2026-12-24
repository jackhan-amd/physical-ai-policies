#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3";model="${4:-pi0}"
export LD_LIBRARY_PATH="$r/runtimes/openpi-video-libs:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export JAX_PLATFORMS=cpu OPENPI_DATA_HOME="$m/openpi" TOKENIZERS_PARALLELISM=false
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export TORCH_COMPILE_DISABLE=1 MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST
export TMPDIR="/tmp/physical-ai-policies-spikes-${USER}-${RUN_ID}"
mkdir -p "$TMPDIR"
trap 'if [[ "$TMPDIR" == /tmp/physical-ai-policies-spikes-* ]]; then rm -rf -- "$TMPDIR"; fi' EXIT
unset HF_TOKEN
rocm-smi --showuse --showpids
"$r/envs/openpi/bin/python" "$r/project/recipes/robotics/openpi/finetuning/openpi_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/openpi-finetune" --model "$model"
