#!/usr/bin/env bash
set -euo pipefail
work_root="$1"
python_bin="$2"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}"
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$work_root/compat"
for library_name in libdrm_amdgpu libdrm; do
    library_path=$(/sbin/ldconfig -p | awk -v name="$library_name" '$1 ~ ("^" name "\\.so\\.[0-9]+$") && !found {print $NF; found=1}')
    if [[ -n "$library_path" && ! -e "$work_root/compat/$library_name.so" ]]; then
        ln -s "$library_path" "$work_root/compat/$library_name.so"
    fi
done
export LD_LIBRARY_PATH="$work_root/compat:${LD_LIBRARY_PATH:-}"
"$python_bin" "$work_root/preflight.py" --output "$work_root/artifacts/preflight" --expected-gpu Instinct
