#!/usr/bin/env bash
# Build UniDriveVLA operators with its documented PyTorch 2.5.1 line, using ROCm.
set -euo pipefail
work_root="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 -m venv "$work_root/envs/unidrive-torch25"
"$work_root/envs/unidrive-torch25/bin/pip" install --index-url https://download.pytorch.org/whl/rocm6.2 \
    torch==2.5.1 torchvision==0.20.1
"$work_root/envs/unidrive-torch25/bin/pip" install numpy==1.26.4 packaging==26.4 \
    setuptools==75.6.0 wheel==0.45.1 ninja==1.11.1.4 psutil==7.2.2 \
    pyyaml==6.0.5 addict==2.4.0 yapf==0.43.0
source_root="$work_root/compat-sources/unidrivevla-torch25"
if [[ ! -e "$source_root" ]]; then
    mkdir -p "$work_root/compat-sources"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$work_root/sources/unidrivevla" worktree add --detach \
        "$source_root" 9ab5308c8146cd1124d11cbc315144852b56b5bb
fi
[[ "$(git -C "$source_root" rev-parse HEAD)" == 9ab5308c8146cd1124d11cbc315144852b56b5bb ]]
patch="$work_root/project/recipes/driving/unidrivevla/patches/mmcv-carafe-hip-half.patch"
if git -C "$source_root" apply --check "$patch"; then
    git -C "$source_root" apply "$patch"
elif ! git -C "$source_root" apply --reverse --check "$patch"; then
    echo 'The CARAFE compatibility patch does not match this checkout.' >&2
    exit 2
fi
export MMCV_WITH_OPS=1 FORCE_CUDA=1 MMCV_NO_Compiler_CHECK=1 PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=4
cd "$source_root/third_party/mmcv-1.7.2"
"$work_root/envs/unidrive-torch25/bin/python" setup.py build_ext --inplace
patch="$work_root/project/recipes/driving/unidrivevla/patches/unidrive-aggregation-hip-filenames.patch"
if git -C "$source_root" apply --check "$patch"; then
    git -C "$source_root" apply "$patch"
elif ! git -C "$source_root" apply --reverse --check "$patch"; then
    echo 'The aggregation filename compatibility patch does not match.' >&2
    exit 2
fi
cd "$source_root/nuScenes/projects/mmdet3d_plugin/ops"
# HIPify otherwise maps the binding and CUDA unit to the same HIP filename.
cp src/deformable_aggregation.cpp src/deformable_aggregation_binding.cpp
"$work_root/envs/unidrive-torch25/bin/python" setup.py build_ext --inplace
"$work_root/envs/unidrive-torch25/bin/pip" freeze > "$work_root/artifacts/unidrive-torch25-freeze.txt"
