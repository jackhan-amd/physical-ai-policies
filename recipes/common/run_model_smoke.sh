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
if [[ "$model" == smolvla ]]; then
    dataset_revision=$("$work_root/envs/smolvla/bin/python" -c \
        'import json,sys; c=json.load(open(sys.argv[1])); print(c["cases"]["smolvla-instinct-rocm72-ft3"]["dataset"]["revision"])' \
        "$work_root/project/configs/reviewed-smokes.json")
    "$work_root/envs/smolvla/bin/python" "$work_root/project/recipes/robotics/smolvla/inference/smolvla_smoke.py" \
        --models-root "$models_root" --data-root "$data_root" \
        --asset-record "$work_root/artifacts/checkpoints.json" \
        --output "$work_root/artifacts/$RUN_ID/smolvla" --optimizer-steps 3 \
        --dataset-revision "$dataset_revision"
elif [[ "$model" == alpamayo2-edge-fixture ]]; then
    "$work_root/envs/alpamayo2-edge/bin/python" "$work_root/project/recipes/driving/_shared/alpamayo/inference/alpamayo_fixture_smoke.py" \
        --work-root "$work_root" --models-root "$models_root" --data-root "$data_root" \
        --output "$work_root/artifacts/$RUN_ID/alpamayo2-edge-fixture"
elif [[ "$model" == alpamayo2-edge ]]; then
    # The model is already local; route dataset SDK downloads to data storage.
    export HF_HUB_CACHE="$data_root/physical-ai-av/hub"
    "$work_root/envs/alpamayo2-edge/bin/python" "$work_root/project/recipes/driving/_shared/alpamayo/inference/alpamayo_smoke.py" \
        --work-root "$work_root" --models-root "$models_root" \
        --data-root "$data_root" \
        --output "$work_root/artifacts/$RUN_ID/alpamayo2-edge"
else
    echo "Unknown smoke case" >&2; exit 2
fi
