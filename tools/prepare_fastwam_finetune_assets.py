"""Acquire the publisher's complete LIBERO-spatial suite for native FastWAM training."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();os.environ.pop('HF_TOKEN',None);os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download
uri='yuanty/LIBERO-fastwam';revision='ee018b997c430bb12b5bf3c892d744798c5a2f91'
subdir='lerobot_v30/libero_spatial_no_noops_lerobot';target=a.data_root/'fastwam-libero'/revision
snapshot_download(uri,repo_type='dataset',revision=revision,local_dir=target,allow_patterns=['README.md',subdir+'/**'],max_workers=3)
files=[]
for file in sorted(target.rglob('*')):
 if not file.is_file() or '.cache' in file.relative_to(target).parts:continue
 with file.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
 files.append(dict(file=file.relative_to(target).as_posix(),bytes=file.stat().st_size,sha256=sha))
info=json.loads((target/subdir/'meta/info.json').read_text());assert info['codebase_version'].startswith('v3.')
result=dict(status='DATA_READY',model='fastwam',uri=uri,revision=revision,dataset_relative=str((target/subdir).relative_to(a.data_root)),metadata=info,files=files,scope='Complete publisher LIBERO-spatial suite; other suites excluded')
(a.work_root/'artifacts/fastwam-finetune-assets.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(status=result['status'],revision=revision,episodes=info['total_episodes'],frames=info['total_frames'],files=len(files),bytes=sum(x['bytes'] for x in files))),flush=True)
