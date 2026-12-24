#!/usr/bin/env bash
# Prepare the publisher's pinned LeRobot dependency and convert public checkpoints.
set -euo pipefail
work_root="$1"; models_root="$2"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$models_root/huggingface" HF_HUB_CACHE="$models_root/huggingface/hub"
export OPENPI_DATA_HOME="$models_root/openpi"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
src="$work_root/sources/openpi-lerobot"
commit=0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
if [[ ! -e "$src" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout https://github.com/huggingface/lerobot.git "$src"
    git -C "$src" fetch --depth 1 origin "$commit"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$src" checkout --detach "$commit"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$commit" ]]
"$work_root/envs/openpi/bin/pip" install --no-deps -e "$src"
"$work_root/envs/openpi/bin/pip" install -c "$work_root/torch-constraints.txt" \
    datasets==3.6.0 hydra-core==1.3.2 omegaconf==2.3.0 draccus==0.10.0 av==15.1.0 \
    numpy==1.26.4 pyarrow==18.1.0 pandas==2.2.3 fsspec==2025.3.0 gcsfs==2025.3.0 jsonlines==4.0.0 deepdiff==8.6.1 termcolor
"$work_root/envs/openpi/bin/python" -c 'from openpi.policies.policy_config import create_trained_policy; print("OPENPI_POLICY_IMPORT_OK")'
for model in pi0 pi05; do
    checkpoint=$("$work_root/envs/openpi/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_relative"])' "$work_root/artifacts/$model-checkpoint.json")
    "$work_root/envs/openpi/bin/python" "$work_root/sources/openpi/examples/convert_jax_model_to_pytorch.py" \
        --checkpoint-dir "$models_root/$checkpoint" --config-name "${model}_aloha" \
        --output-path "$models_root/$checkpoint/pytorch-bfloat16" --precision bfloat16
    cp -r "$models_root/$checkpoint/assets" "$models_root/$checkpoint/pytorch-bfloat16/"
    sha256sum "$models_root/$checkpoint/pytorch-bfloat16/model.safetensors" > "$work_root/artifacts/$model-pytorch-sha256.txt"
done
"$work_root/envs/openpi/bin/pip" freeze > "$work_root/artifacts/openpi-serving-freeze.txt"
