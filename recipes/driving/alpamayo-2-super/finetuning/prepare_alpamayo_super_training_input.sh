#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
export ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
unset HF_TOKEN
"$r/envs/alpamayo-super-training/bin/python" "$r/project/recipes/driving/alpamayo-2-super/finetuning/alpamayo_super_training_input.py" --work-root "$r" --models-root "$m" --data-root "$d"
