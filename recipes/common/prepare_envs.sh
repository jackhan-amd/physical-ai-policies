#!/usr/bin/env bash
# Create disposable model environments around an isolated ROCm wheel base.
set -euo pipefail
work_root="$1"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$work_root/envs"
smol_constraints=()
alpa_constraints=()
smol_lock="$work_root/project/configs/environments/smolvla-instinct.txt"
if [[ -f "$smol_lock" ]]; then smol_constraints=(-c "$smol_lock"); fi
alpa_lock="$work_root/project/configs/environments/alpamayo2-edge-instinct.txt"
if [[ -f "$alpa_lock" ]]; then alpa_constraints=(-c "$alpa_lock"); fi
printf '%s\n' 'torch==2.14.1+rocm7.2' 'torchvision==0.29.1+rocm7.2' > "$work_root/torch-constraints.txt"
python3.12 -m venv "$work_root/envs/torch312-base"
"$work_root/envs/torch312-base/bin/pip" install --index-url https://download.pytorch.org/whl/rocm7.2 \
    -c "$work_root/torch-constraints.txt" "${smol_constraints[@]}" torch torchvision
base_site=$("$work_root/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for model in smolvla alpamayo2-edge; do
    python3.12 -m venv "$work_root/envs/$model"
    model_site=$("$work_root/envs/$model/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$base_site" > "$model_site/rocm-base.pth"
done
"$work_root/envs/smolvla/bin/pip" install -c "$work_root/torch-constraints.txt" \
    "${smol_constraints[@]}" -e "$work_root/sources/lerobot[smolvla,dataset]"
"$work_root/envs/alpamayo2-edge/bin/pip" install -c "$work_root/torch-constraints.txt" \
    "${alpa_constraints[@]}" \
    transformers==5.17.0 'accelerate>=1.12,<2' 'huggingface-hub>=1.31,<2' \
    'safetensors>=0.8,<1' 'einops>=0.8.1' 'hydra-core>=1.3.2' 'numpy>=2' \
    'pillow>=11' 'scipy>=1.16' colorlog physical-ai-av==0.2.0 matplotlib
# The upstream exact CUDA Torch pins are replaced by the explicit ROCm constraint.
# Add the package without allowing its dependency metadata to replace that base.
"$work_root/envs/alpamayo2-edge/bin/pip" install --no-deps -e "$work_root/sources/alpamayo2-edge"
for model in smolvla alpamayo2-edge; do
    "$work_root/envs/$model/bin/pip" freeze > "$work_root/artifacts/$model-freeze.txt"
done

# Loopback serving transport for the recorded Alpamayo Edge smoke.
"$work_root/envs/alpamayo2-edge/bin/pip" install --no-deps websockets==16.0 msgpack==1.1.1
