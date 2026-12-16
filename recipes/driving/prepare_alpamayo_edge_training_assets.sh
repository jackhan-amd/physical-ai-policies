#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
"$r/envs/alpamayo2-edge-training/bin/python" - "$m" <<'PYMODEL'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
revision='b92b6aa326bd3e2235db28f248ad5a30b5890e64'
snapshot_download('nvidia/Alpamayo2-Edge',revision=revision,local_dir=Path(sys.argv[1])/'checkpoints/alpamayo2-edge'/revision,max_workers=3)
print('EDGE_CHECKPOINT_READY',flush=True)
PYMODEL
"$r/envs/alpamayo2-edge-training/bin/python" "$r/sources/alpamayo-recipes/scripts/download_pai.py" --revision 33f9bf447ed3bcb7d545ce13f4226f824214fafb --profile edge --chunk-ids 0-1 --camera camera_front_wide_120fov --labels egomotion --output-dir "$d/alpamayo-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb"
