#!/usr/bin/env bash
set -euo pipefail
r="$1"; m="$2"; d="$3"; assets="$4"
export LD_LIBRARY_PATH="$r/runtimes/dit4dit-video-libs:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export HF_HOME="$m/huggingface" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
export PYTHONPATH="$r/sources/faster-action-models/DiT4DiT:${PYTHONPATH:-}"
cd "$r/sources/faster-action-models/DiT4DiT"
"$r/envs/dit4dit-training/bin/python" "$r/project/recipes/robotics/faster-action-models/finetuning/dit4dit_training_input.py" --work-root "$r" --data-root "$d" --asset-root "$assets" --output "$r/artifacts/dit4dit-native-input"
