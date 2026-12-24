#!/usr/bin/env bash
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" MAX_JOBS=4
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE FLASH_ATTENTION_FORCE_BUILD=TRUE
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
src="$r/sources/flash-attention-v2.8.3-training"
pin=060c9188beec3a8b62b33a3bfa6d5d2d44975fab
if [[ ! -e "$src" ]]; then
 git clone --filter=blob:none --no-checkout https://github.com/Dao-AILab/flash-attention.git "$src"
 git -C "$src" fetch --depth=1 origin "$pin"
 git -C "$src" checkout --detach "$pin"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ]]
python3.12 -m venv "$r/envs/unidrive-training25"
py="$r/envs/unidrive-training25/bin/python"
site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
base_site=$("$r/envs/unidrive-torch25/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
printf 'import site;site.addsitedir("%s")\n' "$base_site" > "$site/native-dependencies.pth"
"$py" -m pip install --no-deps setuptools==75.6.0 wheel==0.45.1 packaging==24.2 ninja==1.11.1.3 triton==3.1.0
"$py" -m pip install --no-build-isolation --no-deps "$src"
"$py" -m pip install --no-deps pytest==8.4.2 pluggy==1.6.0 iniconfig==2.1.0
"$py" "$r/project/recipes/driving/unidrivevla/setup/patch_unidrive_flash_import.py" --work-root "$r"
"$py" -c 'import flash_attn,triton,torch;print("TRAINING_ATTENTION_ENV_READY",flash_attn.__version__,triton.__version__,torch.__version__,flush=True)'
git -C "$src" rev-parse HEAD > "$r/artifacts/flash-attn-training-source-commit.txt"
"$py" -m pip freeze > "$r/artifacts/unidrive-training-freeze.txt"
