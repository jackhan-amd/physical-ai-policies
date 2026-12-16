#!/usr/bin/env bash
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
src="$r/sources/alpamayo15-training"
pin=f3198c2f6158e1158ae8cb4fc7d7716bd25085bb
if [[ ! -e "$src" ]]; then
 git clone --filter=blob:none --no-checkout https://github.com/NVlabs/alpamayo.git "$src"
 git -C "$src" fetch --depth=1 origin "$pin"
 git -C "$src" checkout --detach "$pin"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ]]
[[ "$(git -C "$r/sources/alpamayo-recipes" rev-parse HEAD)" == f8528d43ed1433b9a4d09d547facfe371f1ed527 ]]
python3.12 -m venv "$r/envs/alpamayo15-training"
py="$r/envs/alpamayo15-training/bin/python"
site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
base_site=$("$r/envs/torch312-base/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$site/rocm-base.pth"
"$py" -m pip install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
python3.12 - "$r" <<'PY'
import pathlib,sys,tomllib
r=pathlib.Path(sys.argv[1]);deps=[]
for path in [r/'sources/alpamayo-recipes/recipes/alpamayo1_5_sft/pyproject.toml',r/'sources/alpamayo15-training/pyproject.toml']:
 deps+=tomllib.loads(path.read_text())['project']['dependencies']
skip=('torch==','torch>=','torchvision','flash-attn','alpamayo_r1','alpamayo-recipes')
deps=[x for x in deps if not x.startswith(skip)]
(r/'artifacts/alpa15-native-training-requirements.txt').write_text(chr(10).join(dict.fromkeys(deps))+chr(10))
PY
"$py" -m pip install --no-build-isolation -c "$r/torch-constraints.txt" -r "$r/artifacts/alpa15-native-training-requirements.txt"
"$py" -m pip install --no-deps -e "$src" -e "$r/sources/alpamayo-recipes/src" -e "$r/sources/alpamayo-recipes/recipes/alpamayo1_5_sft"
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
"$py" -c 'import alpamayo1_5_sft.train_hf;print("ALPAMAYO15_NATIVE_TRAIN_IMPORT_OK")'
"$py" -m pip freeze > "$r/artifacts/alpa15-training-freeze.txt"
