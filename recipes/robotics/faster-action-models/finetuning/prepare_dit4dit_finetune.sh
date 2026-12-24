#!/usr/bin/env bash
# Native ROCm training overlay in its own environment; reuse reviewed model dependencies.
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
python3.12 -m venv "$r/envs/dit4dit-training"
train_site=$("$r/envs/dit4dit-training/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
base_site=$("$r/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
model_site=$("$r/envs/dit4dit/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$train_site/rocm-base.pth"
printf 'import site; site.addsitedir("%s")\n' "$model_site" > "$train_site/serving-dependencies.pth"
"$r/envs/dit4dit-training/bin/pip" install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
"$r/envs/dit4dit-training/bin/pip" install --no-build-isolation -c "$r/torch-constraints.txt" -r "$r/sources/faster-action-models/DiT4DiT/environments/requirements-train-rocm.txt" av==15.1.0
"$r/envs/dit4dit-training/bin/pip" install --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==1.0.0+cpu
"$r/envs/dit4dit-training/bin/python" "$r/project/tools/prepare_video_runtime.py" --work-root "$r" --runtime-name dit4dit-video-libs
export LD_LIBRARY_PATH="$r/runtimes/dit4dit-video-libs:$LD_LIBRARY_PATH"
export PYTHONPATH="$r/sources/faster-action-models/DiT4DiT:${PYTHONPATH:-}"
"$r/envs/dit4dit-training/bin/python" -c 'import distutils.ccompiler; import deepspeed; import DiT4DiT.training.train; print("DIT4DIT_NATIVE_TRAIN_IMPORT_OK")'
"$r/envs/dit4dit-training/bin/pip" freeze > "$r/artifacts/dit4dit-training-freeze.txt"
