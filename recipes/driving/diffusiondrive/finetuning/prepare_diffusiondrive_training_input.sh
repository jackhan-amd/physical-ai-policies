#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/compat:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export XDG_CACHE_HOME="$r/cache" TMPDIR="$r/tmp" MPLCONFIGDIR="$r/runtimes/matplotlib"
"$r/envs/navsim/bin/python" "$r/project/recipes/driving/diffusiondrive/finetuning/diffusiondrive_training_input.py" --work-root "$r" --models-root "$m" --data-root "$d" --output "$r/artifacts/diffusiondrive-native-input"
