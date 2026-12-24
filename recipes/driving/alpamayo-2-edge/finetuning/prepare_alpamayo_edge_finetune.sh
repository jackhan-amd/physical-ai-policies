#!/usr/bin/env bash
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
python3.12 -m venv "$r/envs/alpamayo2-edge-training"
train_site=$("$r/envs/alpamayo2-edge-training/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
base_site=$("$r/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
model_site=$("$r/envs/alpamayo2-edge/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$train_site/rocm-base.pth"
printf 'import site; site.addsitedir("%s")\n' "$model_site" > "$train_site/model-dependencies.pth"
python3.12 - "$r" <<'PY'
import pathlib,sys,tomllib,subprocess
r=pathlib.Path(sys.argv[1]);source=r/'sources/alpamayo-recipes'
assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()=='f8528d43ed1433b9a4d09d547facfe371f1ed527'
deps=tomllib.loads((source/'recipes/alpamayo2edge_sft/pyproject.toml').read_text())['project']['dependencies']
deps=[x for x in deps if not x.startswith(('torch==','torchvision','alpamayo2-edge @'))]
(r/'artifacts/alpaedge-native-training-requirements.txt').write_text(chr(10).join(deps)+chr(10))
PY
py="$r/envs/alpamayo2-edge-training/bin/python"
"$py" -m pip install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
"$py" -m pip install --no-build-isolation -c "$r/torch-constraints.txt" -r "$r/artifacts/alpaedge-native-training-requirements.txt"
"$py" -m pip install --no-deps -e "$r/sources/alpamayo-recipes/src" -e "$r/sources/alpamayo-recipes/recipes/alpamayo2edge_sft"
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
"$py" -c 'import distutils.ccompiler;import alpamayo2edge_sft.train_hf;print("ALPAMAYO_EDGE_NATIVE_TRAIN_IMPORT_OK")'
"$py" -m pip freeze > "$r/artifacts/alpaedge-training-freeze.txt"
