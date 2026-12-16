#!/usr/bin/env bash
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$r/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
"$r/runtimes/python310-20251120/python/bin/python3.10" -m venv "$r/envs/simlingo-training310"
py="$r/envs/simlingo-training310/bin/python"
train_site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
model_site=$("$r/envs/simlingo310/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
printf 'import site; site.addsitedir("%s")\n' "$model_site" > "$train_site/native-serving-dependencies.pth"
printf '%s\n' 'torch==2.5.0+rocm6.2' 'torchvision==0.20.0+rocm6.2' 'numpy==1.26.4' 'transformers==4.40.1' 'peft==0.11.1' > "$r/artifacts/simlingo-training-constraints.txt"
"$py" -m pip install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
"$py" -m pip install --no-build-isolation -c "$r/artifacts/simlingo-training-constraints.txt" deepspeed==0.16.4 wandb==0.23.1 tensorboard==2.18.0 GitPython==3.1.44
export PYTHONPATH="$r/sources/simlingo" CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
"$py" -c 'import simlingo_training.train;print("SIMLINGO_NATIVE_TRAIN_IMPORT_OK")'
"$py" -m pip freeze > "$r/artifacts/simlingo-training-freeze.txt"
