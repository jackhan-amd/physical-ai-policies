#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
"$r/envs/simlingo310/bin/python" "$r/project/recipes/driving/simlingo/finetuning/prepare_simlingo_finetune_input.py" --work-root "$r" --models-root "$m" --data-root "$d"
