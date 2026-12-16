#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
unset HF_TOKEN
py="$r/envs/alpamayo15-training/bin/python"
"$py" - "$m" <<'PYPINS'
from huggingface_hub import snapshot_download
from pathlib import Path
import sys
m=Path(sys.argv[1])
snapshot_download('nvidia/Alpamayo-1.5-10B',revision='b12f967150b28ca76775aadc89a6dcc3140041bc',local_dir=m/'checkpoints/alpamayo-1.5/b12f967150b28ca76775aadc89a6dcc3140041bc',max_workers=3)
snapshot_download('nvidia/Cosmos-Reason2-8B',revision='a9fae2cf89dc64db96b12860417f0eb403013bb9',cache_dir=m/'huggingface/hub',allow_patterns=['*.json','*.txt','*.jinja'],max_workers=3)
PYPINS
# Publisher Stage-2 navigation example; restrict to its own validation chunk.
"$py" "$r/sources/alpamayo-recipes/scripts/download_pai.py" --revision 33f9bf447ed3bcb7d545ce13f4226f824214fafb --profile legacy --chunk-ids 2868 --camera camera_front_wide_120fov camera_cross_left_120fov camera_cross_right_120fov camera_front_tele_30fov --calibration camera_intrinsics sensor_extrinsics --labels egomotion --output-dir "$d/alpamayo15-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb"
"$py" - "$r" "$m" <<'PYCONVERT'
from pathlib import Path
import json,runpy,subprocess,sys
r,m=map(Path,sys.argv[1:]);src=m/'checkpoints/alpamayo-1.5/b12f967150b28ca76775aadc89a6dcc3140041bc';out=m/'derived/alpamayo15-a1/b12f967150b28ca76775aadc89a6dcc3140041bc';script=r/'sources/alpamayo-recipes/scripts/convert_checkpoint.py'
if out.exists():
 native=runpy.run_path(str(script));expected=native['_convert_config'](json.loads((src/'config.json').read_text()),model_type='alpamayo_r1',architectures=['AlpamayoR1'],target_table=native['_A15_TO_A1'])
 assert json.loads((out/'config.json').read_text())==expected
 for shard in src.glob('*.safetensors'):assert (out/shard.name).is_symlink() and (out/shard.name).resolve()==shard.resolve()
 print('EXISTING_NATIVE_CONVERSION_VERIFIED',flush=True)
else:subprocess.run([sys.executable,str(script),'to-a1','--input',str(src),'--output',str(out)],check=True)
PYCONVERT
printf '%s\n' ALPAMAYO15_TRAINING_ASSETS_READY
