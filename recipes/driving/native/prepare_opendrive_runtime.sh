#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
runtime="$WORK_ROOT/runtimes/python310-20251120/python"
: "${runtime:?}"
export LD_LIBRARY_PATH="$runtime/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}" DS_BUILD_OPS=0
if [[ ! -x "$WORK_ROOT/envs/opendrivevla/bin/python" ]]; then
 "$runtime/bin/python3.10" -m venv "$WORK_ROOT/envs/opendrivevla"
fi
export PATH="$WORK_ROOT/envs/opendrivevla/bin:$PATH"
python -m pip install pip==25.3 setuptools==75.6.0 wheel==0.45.1
python -m pip install --extra-index-url https://download.pytorch.org/whl/rocm6.2 --no-build-isolation -r "$recipe_dir/opendrive-runtime-requirements.txt"
python -m pip install --no-deps nuscenes-devkit==1.1.10 lyft-dataset-sdk==0.0.8
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install --no-deps opencv-python-headless==4.8.0.76
python "$recipe_dir/register_sources.py" "${cli[@]}" --engine opendrive
python -m pip freeze > "$WORK_ROOT/artifacts/opendrive-runtime-freeze.txt"
python -c 'import projects.mmdet3d_plugin; from drivevla.data_utils.nuscenes_llava_dataset import LLaVANuScenesDataset; from llava.model.builder import load_pretrained_model; print("NATIVE_DATASET_MODEL_BUILDER_IMPORT_OK")'
