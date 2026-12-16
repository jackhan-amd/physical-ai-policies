#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export PATH="$WORK_ROOT/envs/unidrive-torch25/bin:$PATH"
export LD_LIBRARY_PATH="$WORK_ROOT/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE FLASH_ATTENTION_FORCE_BUILD=TRUE BUILD_TARGET=rocm MAX_JOBS=2 GPU_ARCHS=gfx942
source="$WORK_ROOT/sources/flash-attention-v2.7.4.post1"
target="$WORK_ROOT/sources/flash-attention-v2.7.4.post1-triton"
if [[ ! -d "$source/.git" ]]; then
 git clone --depth=1 --branch v2.7.4.post1 https://github.com/Dao-AILab/flash-attention.git "$source"
fi
[[ "$(git -C "$source" rev-parse HEAD)" == 5231d95fe13733fb534c01895f7ea88c6a6c7793 ]]
mkdir -p "$target" "$WORK_ROOT/wheels/unidrive-triton" "$WORK_ROOT/artifacts/unidrive-triton"
git -C "$source" archive 5231d95fe13733fb534c01895f7ea88c6a6c7793 | tar -x -C "$target"
cd "$target"
python -m pip wheel . --no-build-isolation --no-deps --wheel-dir "$WORK_ROOT/wheels/unidrive-triton"
python -m pip install --no-deps "$WORK_ROOT"/wheels/unidrive-triton/flash_attn-2.7.4.post1-*.whl
cp -p LICENSE "$WORK_ROOT/artifacts/unidrive-triton/LICENSE"
git -C "$source" rev-parse HEAD > "$WORK_ROOT/artifacts/unidrive-triton/source-revision.txt"
sha256sum "$WORK_ROOT"/wheels/unidrive-triton/flash_attn-2.7.4.post1-*.whl > "$WORK_ROOT/artifacts/unidrive-triton/wheel-sha256.txt"
python -c 'from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func; import projects.mmdet3d_plugin; print("MODEL_REGISTRY_IMPORT_OK")'
printf '%s\n' 'SERVING eval dropout=0 ONLY. Official Triton backend rejects nonzero dropout; UniDrive training dropout0.1 is unsupported. GPU validation is separate.' > "$WORK_ROOT/artifacts/unidrive-triton/LIMITATION.txt"
