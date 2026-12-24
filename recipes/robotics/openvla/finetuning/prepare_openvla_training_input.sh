#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=4
cd "$r/sources/openvla"
"$r/envs/openvla-training310/bin/python" "$r/project/recipes/robotics/openvla/finetuning/openvla_training_input.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/openvla-native-input"
