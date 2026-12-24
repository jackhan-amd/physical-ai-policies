#!/usr/bin/env bash
# Candidate native OpenDriveVLA ops build; model validation is separate.
set -euo pipefail
work_root="$1"
runtime="$work_root/runtimes/python310-20251120/python"
export LD_LIBRARY_PATH="$runtime/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
"$runtime/bin/python3.10" -m venv "$work_root/envs/opendrivevla"
export PATH="$work_root/envs/opendrivevla/bin:$PATH"
python -m pip install pip==25.3
python -m pip install --index-url https://download.pytorch.org/whl/rocm6.2 --extra-index-url https://pypi.org/simple \
    torch==2.5.1+rocm6.2 torchvision==0.20.1+rocm6.2
python -m pip install numpy==1.26.4 packaging==26.4 setuptools==75.6.0 wheel==0.45.1 \
    ninja==1.11.1.4 psutil==7.2.2 pyyaml==6.0.5 addict==2.4.0 yapf==0.40.1
source_root="$work_root/compat-sources/opendrivevla-torch25"
if [[ ! -e "$source_root" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git -C "$work_root/sources/opendrivevla" worktree add --detach "$source_root" 10e8095bc618d508cb70cca37b6956ac4db6e9f3
fi
[[ "$(git -C "$source_root" rev-parse HEAD)" == 10e8095bc618d508cb70cca37b6956ac4db6e9f3 ]]
patch="$work_root/project/recipes/driving/opendrivevla/patches/opendrive-mmcv-carafe-hip-half.patch"
if git -C "$source_root" apply --check "$patch"; then
    git -C "$source_root" apply "$patch"
else
    git -C "$source_root" apply --reverse --check "$patch"
fi
export MMCV_WITH_OPS=1 FORCE_CUDA=1 MMCV_NO_Compiler_CHECK=1 PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=2
cd "$source_root/third_party/mmcv_1_7_2"
python setup.py build_ext --inplace
python -m pip freeze > "$work_root/artifacts/opendrive-build-freeze.txt"
