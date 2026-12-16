#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}" DS_BUILD_OPS=0
if [[ ! -x "$WORK_ROOT/envs/unidrive-torch25/bin/python" ]]; then
 python3.12 -m venv "$WORK_ROOT/envs/unidrive-torch25"
fi
export PATH="$WORK_ROOT/envs/unidrive-torch25/bin:$PATH"
python -m pip install pip==25.0.1 setuptools==75.6.0 wheel==0.45.1
python -m pip install --extra-index-url https://download.pytorch.org/whl/rocm6.2 --no-build-isolation -r "$recipe_dir/unidrive-runtime-requirements.txt"
python -m pip install --no-deps nuscenes-devkit==1.1.10 lyft-dataset-sdk==0.0.8
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install --no-deps opencv-python-headless==4.8.0.76
python "$recipe_dir/register_sources.py" "${cli[@]}" --engine unidrive
python "$recipe_dir/prepare_unidrive_geos.py" "${cli[@]}"
bash "$recipe_dir/prepare_unidrive_flash_triton.sh" "${cli[@]}"
python -m pip freeze > "$WORK_ROOT/artifacts/unidrive-runtime-freeze.txt"
