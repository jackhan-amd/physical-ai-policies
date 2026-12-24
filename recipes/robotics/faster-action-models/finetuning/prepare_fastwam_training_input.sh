#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3";assets="$4"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_DATASETS_CACHE="$d/huggingface/datasets"
export FASTWAM_COMPILE=0 TORCH_COMPILE_DISABLE=1 TMPDIR="$r/tmp"
"$r/envs/fastwam-training/bin/python" "$r/project/tools/prepare_video_runtime.py" --work-root "$r" --runtime-name fastwam-video-libs
export LD_LIBRARY_PATH="$r/runtimes/fastwam-video-libs:$LD_LIBRARY_PATH"
"$r/envs/fastwam-training/bin/python" "$r/project/recipes/robotics/faster-action-models/finetuning/fastwam_training_input.py" --work-root "$r" --models-root "$m" --data-root "$d" --asset-root "$assets"
