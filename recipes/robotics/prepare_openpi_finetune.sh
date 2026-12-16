#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3";model="${4:-pi0}"
case "$model" in pi0) asset_helper=prepare_openpi_finetune_assets.py; frames=512;; pi05) asset_helper=prepare_pi05_finetune_assets.py; frames=64;; *) exit 2;; esac
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TMPDIR="$r/tmp" OPENPI_DATA_HOME="$m/openpi"
unset HF_TOKEN
"$r/envs/openpi/bin/python" "$r/project/tools/$asset_helper" --work-root "$r" --models-root "$m" --data-root "$d"
"$r/envs/openpi/bin/pip" install --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==1.0.0+cpu
"$r/envs/openpi/bin/python" "$r/project/tools/prepare_video_runtime.py" --work-root "$r" --runtime-name openpi-video-libs
export LD_LIBRARY_PATH="$r/runtimes/openpi-video-libs:$LD_LIBRARY_PATH"
"$r/envs/openpi/bin/python" "$r/project/tools/prepare_openpi_finetune_stats.py" --work-root "$r" --models-root "$m" --data-root "$d" --max-frames "$frames" --model "$model"
