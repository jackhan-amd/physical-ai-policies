#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE MPLCONFIGDIR="$r/runtimes/unidrive-matplotlib" MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
"$r/envs/unidrive-training25/bin/python" "$r/project/recipes/driving/unidrivevla/finetuning/unidrive_training_input.py" --work-root "$r" --models-root "$m" --data-root "$d"
