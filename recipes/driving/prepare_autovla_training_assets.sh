#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
py="$r/envs/navsim/bin/python"
"$py" "$r/project/tools/prepare_driving_serving_assets.py" --work-root "$r" --models-root "$m" --data-root "$d" --only autovla-backbone --only openscene-mini
"$py" "$r/project/tools/prepare_recorded_driving_case.py" --work-root "$r" --data-root "$d" --only openscene-mini
"$py" "$r/project/tools/prepare_navsim_maps.py" --work-root "$r" --data-root "$d"
"$py" - "$r" "$m" <<'PYCHECKPOINT'
from pathlib import Path
from huggingface_hub import hf_hub_download
import json,sys
r,m=map(Path,sys.argv[1:]);revision='a7d7ba3ed7529b248d2694c2defa31b35208340f';relative='checkpoints/autovla/'+revision
hf_hub_download('Zewei-Zhou/AutoVLA','AutoVLA_PDMS_89.ckpt',revision=revision,local_dir=m/relative)
(r/'artifacts/autovla-checkpoint.json').write_text(json.dumps(dict(model='autovla',uri='Zewei-Zhou/AutoVLA',revision=revision,checkpoint_relative=relative,status='SNAPSHOT_READY',include=['AutoVLA_PDMS_89.ckpt']),indent=2)+chr(10))
print('AUTOVLA_TRAINING_ASSETS_READY',flush=True)
PYCHECKPOINT
