#!/usr/bin/env bash
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
src="$r/sources/alpamayo2-super-training"
pin=9596749e33552468f3ae70da8c237bdd0401e59a
if [[ ! -e "$src" ]]; then
 git clone --filter=blob:none --no-checkout https://github.com/NVlabs/alpamayo2.git "$src"
 git -C "$src" fetch --depth=1 origin "$pin"
 git -C "$src" checkout --detach "$pin"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]]
[[ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ]]
[[ "$(git -C "$r/sources/alpamayo-recipes" rev-parse HEAD)" == f8528d43ed1433b9a4d09d547facfe371f1ed527 ]]
python3.12 -m venv "$r/envs/alpamayo-super-training"
py="$r/envs/alpamayo-super-training/bin/python"
site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
base_site=$("$r/envs/torch312-base/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$site/rocm-base.pth"
"$py" -m pip install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
python3.12 - "$r" <<'PY'
import pathlib,sys,tomllib
r=pathlib.Path(sys.argv[1]);deps=[]
for path in [r/'sources/alpamayo-recipes/recipes/alpamayo2_sft/pyproject.toml',r/'sources/alpamayo2-super-training/pyproject.toml']:
 deps+=tomllib.loads(path.read_text())['project']['dependencies']
skip=('torch==','torch>=','torchvision','flash-attn','alpamayo2_super','alpamayo-recipes')
deps=[x for x in deps if not x.startswith(skip)]
(r/'artifacts/alpasuper-native-training-requirements.txt').write_text(chr(10).join(dict.fromkeys(deps))+chr(10))
PY
"$py" -m pip install --no-build-isolation -c "$r/torch-constraints.txt" -r "$r/artifacts/alpasuper-native-training-requirements.txt"
"$py" -m pip install --no-deps -e "$src" -e "$r/sources/alpamayo-recipes/src" -e "$r/sources/alpamayo-recipes/recipes/alpamayo2_sft"
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
"$py" -c 'import alpamayo2_sft.train_hf;print("ALPAMAYO_SUPER_NATIVE_TRAIN_IMPORT_OK")'
"$py" -m pip freeze > "$r/artifacts/alpasuper-training-freeze.txt"
