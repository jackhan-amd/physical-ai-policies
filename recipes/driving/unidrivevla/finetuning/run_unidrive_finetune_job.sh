#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE BWD_MODE=split
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export MPLCONFIGDIR="$r/runtimes/unidrive-matplotlib" MPLBACKEND=Agg TRITON_CACHE_DIR="$r/cache/triton-unidrive-training"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MIOPEN_DISABLE_CACHE=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 NCCL_IB_DISABLE=1
unset HF_TOKEN RANK WORLD_SIZE LOCAL_RANK
"$r/envs/unidrive-training25/bin/python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 "$r/project/recipes/driving/unidrivevla/finetuning/unidrive_finetune_smoke.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/$RUN_ID/unidrive-finetune"
