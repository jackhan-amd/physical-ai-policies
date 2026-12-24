#!/usr/bin/env bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
work_root="$1"; models_root="$2"; data_root="$3"; model="$4"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export HF_HOME="$models_root/huggingface" HF_HUB_CACHE="$models_root/huggingface/hub"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export HF_DATASETS_CACHE="$data_root/huggingface/datasets" HF_LEROBOT_HOME="$data_root/lerobot"
export TORCH_HOME="$models_root/torch" XDG_CACHE_HOME="$work_root/cache" TMPDIR="$work_root/tmp"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 MIOPEN_FIND_MODE=FAST
export LD_LIBRARY_PATH="$work_root/compat:${LD_LIBRARY_PATH:-}"
rocm-smi --showuse --showpids
if [[ "$model" == openvla ]]; then
    "$work_root/envs/openvla/bin/python" "$work_root/project/recipes/robotics/openvla/serving/openvla_serve.py" \
        --work-root "$work_root" --models-root "$models_root" \
        --output "$work_root/artifacts/$RUN_ID/openvla-serving"
elif [[ "$model" == fastwam ]]; then
    "$work_root/envs/fastwam/bin/python" "$work_root/project/recipes/robotics/faster-action-models/serving/fastwam_serve.py" \
        --work-root "$work_root" --asset-root "${5:?Persistent world-model asset root required}" \
        --output "$work_root/artifacts/$RUN_ID/fastwam-serving"
elif [[ "$model" == groot-n1.7 ]]; then
    "$work_root/envs/groot/bin/python" "$work_root/project/recipes/robotics/groot/serving/groot_serve.py" \
        --work-root "$work_root" --models-root "$models_root" \
        --output "$work_root/artifacts/$RUN_ID/groot-serving"
elif [[ "$model" == dit4dit ]]; then
    "$work_root/envs/dit4dit/bin/python" "$work_root/project/recipes/robotics/faster-action-models/serving/dit4dit_serve.py" \
        --work-root "$work_root" --asset-root "${5:?Persistent world-model asset root required}" \
        --output "$work_root/artifacts/$RUN_ID/dit4dit-serving"
elif [[ "$model" == pi0 || "$model" == pi05 ]]; then
    "$work_root/envs/openpi/bin/python" "$work_root/project/recipes/robotics/openpi/serving/openpi_serve.py" \
        --work-root "$work_root" --models-root "$models_root" --model "$model" \
        --output "$work_root/artifacts/$RUN_ID/$model-serving"
elif [[ "$model" == octo ]]; then
    module unload rocm 7.2.1
    export LLVM_PATH="$ROCM_PATH/llvm"
    "$work_root/envs/octo/bin/python" "$work_root/project/recipes/robotics/octo/serving/octo_serve.py" \
        --work-root "$work_root" --models-root "$models_root" \
        --output "$work_root/artifacts/$RUN_ID/octo-serving"
elif [[ "$model" == diffusiondrive ]]; then
    "$work_root/envs/navsim/bin/python" "$work_root/project/recipes/driving/diffusiondrive/serving/diffusiondrive_serve.py" \
        --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" \
        --output "$work_root/artifacts/$RUN_ID/diffusiondrive-serving"
elif [[ "$model" == autovla ]]; then
    "$work_root/envs/navsim/bin/python" "$work_root/project/recipes/driving/autovla/serving/autovla_serve.py" \
        --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" \
        --output "$work_root/artifacts/$RUN_ID/autovla-serving"
elif [[ "$model" == alpamayo2-edge || "$model" == alpamayo-1.5 || "$model" == alpamayo-2-super ]]; then
    model_env=alpamayo-full
    if [[ "$model" == alpamayo2-edge ]]; then model_env=alpamayo2-edge; fi
    "$work_root/envs/$model_env/bin/python" "$work_root/project/recipes/driving/_shared/alpamayo/serving/alpamayo_serve.py" \
        --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" --model "$model" \
        --output "$work_root/artifacts/$RUN_ID/$model-serving"
elif [[ "$model" == simlingo ]]; then
    module unload rocm 7.2.1 python 3.12.10
    export LD_LIBRARY_PATH="$work_root/runtimes/python310-20251120/python/lib:$LD_LIBRARY_PATH"
    "$work_root/envs/simlingo310/bin/python" "$work_root/project/recipes/driving/simlingo/serving/simlingo_serve.py" \
        --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" \
        --output "$work_root/artifacts/$RUN_ID/simlingo-serving"
else
    echo "Serving adapter not registered: $model" >&2; exit 2
fi
