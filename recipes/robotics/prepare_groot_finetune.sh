#!/usr/bin/env bash
# Extend the isolated GR00T serving environment for the publisher stock trainer.
set -euo pipefail
r="$1";d="$2"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp"
"$r/envs/groot/bin/pip" install -c "$r/torch-constraints.txt" wandb==0.23.0 pyarrow==18.1.0
"$r/envs/groot/bin/pip" install --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==1.0.0+cpu
"$r/envs/groot/bin/python" "$r/project/tools/prepare_groot_finetune_assets.py" --work-root "$r" --data-root "$d"
"$r/envs/groot/bin/python" "$r/project/tools/prepare_video_runtime.py" --work-root "$r"
"$r/envs/groot/bin/pip" freeze > "$r/artifacts/groot-finetune-freeze.txt"
