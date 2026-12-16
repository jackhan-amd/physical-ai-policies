#!/usr/bin/env bash
# Preserve the publisher TensorFlow 2.15 data stack in a Python 3.10 environment.
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" MAX_JOBS=4
python3.12 "$r/project/tools/prepare_python310.py" --work-root "$r"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$LD_LIBRARY_PATH"
"$r/runtimes/python310-20251120/python/bin/python3.10" -m venv "$r/envs/openvla-training310"
py="$r/envs/openvla-training310/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/rocm6.2 --extra-index-url https://pypi.org/simple torch==2.5.1+rocm6.2 torchvision==0.20.1+rocm6.2
python3.12 - "$r" <<'PY'
import pathlib,sys,tomllib
r=pathlib.Path(sys.argv[1])
deps=tomllib.loads((r/'sources/openvla/pyproject.toml').read_text())['project']['dependencies']
skip=('torch==','torchvision==','torchaudio==','dlimp @')
deps=[x for x in deps if not x.startswith(skip)]
deps+=['numpy==1.26.4','dlimp @ git+https://github.com/moojink/dlimp_openvla.git@040105d256bd28866cc6620621a3d5f7b6b91b46','tensorflow-addons==0.23.0','tensorflow-probability==0.23.0','tensorflow-metadata==1.14.0']
(r/'artifacts/openvla-native-training-requirements.txt').write_text(chr(10).join(deps)+chr(10))
PY
"$py" -m pip install -r "$r/artifacts/openvla-native-training-requirements.txt"
"$py" -m pip install --no-deps -e "$r/sources/openvla"
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2
cd "$r/sources/openvla"
"$py" -c 'import tensorflow as tf;tf.config.set_visible_devices([], "GPU");import runpy;runpy.run_path("vla-scripts/finetune.py",run_name="native_import_check");print("OPENVLA_NATIVE_TRAIN_IMPORT_OK")'
"$py" -m pip freeze > "$r/artifacts/openvla-training-freeze.txt"
