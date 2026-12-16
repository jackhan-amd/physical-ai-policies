#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export LD_LIBRARY_PATH="$WORK_ROOT/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/opendrivevla/bin/python" "$recipe_dir/prepare_opendrive_native_input.py" "${cli[@]}"
