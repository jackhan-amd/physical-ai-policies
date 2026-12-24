#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
"$r/envs/alpamayo-super-training/bin/python" - "$m" "$r" <<'PYMODEL'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
revision='42485540dd2c60e0784505401b6dac3bede4a06a'
snapshot_download('nvidia/Alpamayo2-Super',revision=revision,local_dir=Path(sys.argv[1])/'checkpoints/alpamayo-2-super'/revision,max_workers=3)
record=dict(model='alpamayo-2-super',uri='nvidia/Alpamayo2-Super',revision=revision,checkpoint_relative='checkpoints/alpamayo-2-super/'+revision,status='SNAPSHOT_READY',include=None)
(Path(sys.argv[2])/'artifacts/alpamayo-2-super-checkpoint.json').write_text(__import__('json').dumps(record,indent=2)+chr(10))
print('SUPER_CHECKPOINT_READY',flush=True)
PYMODEL
"$r/envs/alpamayo-super-training/bin/python" "$r/sources/alpamayo-recipes/scripts/download_pai.py" --revision 33f9bf447ed3bcb7d545ce13f4226f824214fafb --profile edge --chunk-ids 0-1 --camera camera_front_wide_120fov --labels egomotion --output-dir "$d/alpamayo-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb"
