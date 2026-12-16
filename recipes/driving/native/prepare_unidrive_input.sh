#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export LD_LIBRARY_PATH="$WORK_ROOT/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE MPLCONFIGDIR="$WORK_ROOT/runtimes/unidrive-matplotlib"
mkdir -p "$MPLCONFIGDIR/stylelib"
cp -p "$WORK_ROOT/envs/unidrive-torch25/lib/python3.12/site-packages/matplotlib/mpl-data/stylelib/seaborn-v0_8-whitegrid.mplstyle" "$MPLCONFIGDIR/stylelib/seaborn-whitegrid.mplstyle"
"$WORK_ROOT/envs/unidrive-torch25/bin/python" "$recipe_dir/prepare_unidrive_native_input.py" "${cli[@]}"
