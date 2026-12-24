#!/usr/bin/env bash
set -euo pipefail
work_root="$1"; models_root="$2"; data_root="$3"
# The login node needs the user-selected GCC runtime to import the ROCm wheel.
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$models_root/huggingface"
"$work_root/envs/alpamayo2-edge/bin/python" "$work_root/project/tools/prepare_driving_data.py" \
    --work-root "$work_root" --data-root "$data_root"
