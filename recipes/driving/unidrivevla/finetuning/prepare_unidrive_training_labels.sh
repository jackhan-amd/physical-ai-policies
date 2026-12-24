#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$m/huggingface" HF_HUB_CACHE="$m/huggingface/hub" HF_TOKEN_PATH="$HOME/.cache/huggingface/token" TMPDIR="$r/tmp"
unset HF_TOKEN
export CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
"$r/envs/unidrive-training25/bin/python" - "$r" "$d" <<'PY'
from pathlib import Path
import hashlib,json,sys,tarfile
from huggingface_hub import hf_hub_download,HfApi
import numpy as np
r,d=map(Path,sys.argv[1:]);repo='Kevinwjw/Uniscene_mini_dataset';rev='bbcd7fe7f75cc86c973f5a2adb308e815ba74b9b';root=d/'occ3d-nuscenes/mirrors/Uniscene_mini_dataset'/rev
info=HfApi().dataset_info(repo,revision=rev,files_metadata=True);entry=next(s for s in info.siblings if s.rfilename=='gts.tar.gz');print('MIRROR_ASSET',info.id,info.sha,entry.size,entry.lfs,flush=True)
archive=Path(hf_hub_download(repo,'gts.tar.gz',repo_type='dataset',revision=rev,local_dir=root));digest=hashlib.sha256()
with archive.open('rb') as f:
 for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
assert digest.hexdigest()=='0635d1383d8b99cce26a0344ec3ca3c4346f53907a06e82ea525acf7b1abba53'
if entry.lfs:assert digest.hexdigest()==entry.lfs.sha256
out=root/'extracted';out.mkdir(exist_ok=True);count=0;example=None
with tarfile.open(archive,'r|gz') as f:
 for member in f:
  if member.isfile() and member.name.endswith('/labels.npz'):
   f.extract(member,path=out,filter='data');count+=1
   if example is None:example=out/member.name
assert count>0
with np.load(example,allow_pickle=False) as f:
 semantics=f['semantics'];assert semantics.shape==(200,200,16) and semantics.dtype.kind in 'iu' and semantics.min()>=0 and semantics.max()<=17
receipt=dict(status='MIRROR_ACQUIRED_AND_EXTRACTED',repo=repo,revision=rev,official_download='https://drive.google.com/file/d/17HubGsfioQr1d_39VwVPXelobAFo4Xqh/view',mirror_role='Community mirror; byte identity to the official archive is not established',sha256=digest.hexdigest(),bytes=archive.stat().st_size,extracted_root=str(out),label_files=count,example=str(example),example_semantics_shape=list(semantics.shape))
(r/'artifacts/occ3d-mirror-acquisition.json').write_text(json.dumps(receipt,indent=2)+chr(10));print(json.dumps(receipt),flush=True)
PY
