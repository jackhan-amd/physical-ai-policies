#!/usr/bin/env bash
# Create an isolated NAVSIM policy environment; no training is run here.
set -euo pipefail
work_root="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp" DS_BUILD_OPS=0
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for model in navsim; do
    python3.12 -m venv "$work_root/envs/$model"
    model_site=$("$work_root/envs/$model/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
done
"$work_root/envs/navsim/bin/pip" install -c "$work_root/torch-constraints.txt" \
    numpy==1.26.4 contourpy==1.3.3 pytest==8.4.2 pandas==2.2.3 pyarrow==18.1.0 scipy==1.15.3 \
    pytorch-lightning==2.4.0 torchmetrics==1.6.1 timm==1.0.15 diffusers==0.35.2 \
    transformers==4.49.0 tokenizers==0.21.1 peft==0.17.1 accelerate==1.5.2 \
    shapely==2.0.7 geopandas==1.0.1 pyquaternion==0.9.9 pyproj==3.6.1 \
    fiona==1.10.1 rasterio==1.3.11 pyogrio==0.10.0 rtree==1.4.0 \
    scikit-learn==1.5.2 scikit-image==0.25.2 sqlalchemy==1.4.54 \
    hydra-core==1.3.2 omegaconf==2.3.0 opencv-python-headless==4.11.0.86 \
    pillow==11.1.0 websockets==16.0 msgpack==1.2.1 einops==0.8.1 \
    huggingface-hub==0.36.2 sentencepiece==0.2.1 qwen-vl-utils==0.0.10 \
    positional-encodings==6.0.1 ray==2.44.1 ujson retry joblib bokeh==2.4.3 \
    aioboto3==14.1.0 aiofiles==24.1.0 casadi==3.6.7 control==0.9.1
src="$work_root/sources/nuplan-devkit"
commit=ce3c323af01c0d7ec5672f7832ef53f9c679aab0
if [[ ! -e "$src" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout https://github.com/motional/nuplan-devkit.git "$src"
    git -C "$src" fetch --depth 1 origin "$commit"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$src" checkout --detach "$commit"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]]
"$work_root/envs/navsim/bin/pip" install --no-deps -e "$src"
for model in navsim; do
    "$work_root/envs/$model/bin/pip" freeze > "$work_root/artifacts/$model-serving-freeze.txt"
done
