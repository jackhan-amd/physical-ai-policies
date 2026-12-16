"""Acquire pinned native Wan text assets without changing the shared model cache."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();os.environ.pop('HF_TOKEN',None);os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download
assets=[('Wan-AI/Wan2.2-TI2V-5B','921dbaf3f1674a56f47e83fb80a34bac8a8f203e',['models_t5_umt5-xxl-enc-bf16.pth']),('Wan-AI/Wan2.1-T2V-1.3B','37ec512624d61f7aa208f7ea8140a131f93afc9a',['google/umt5-xxl/**'])]
records=[]
for uri,revision,include in assets:
 target=a.models_root/'auxiliary/fastwam-text'/uri.split('/')[-1]/revision
 snapshot_download(uri,revision=revision,local_dir=target,allow_patterns=include,max_workers=2)
 files=[]
 for file in sorted(target.rglob('*')):
  if not file.is_file() or '.cache' in file.relative_to(target).parts:continue
  with file.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
  files.append(dict(file=file.relative_to(target).as_posix(),bytes=file.stat().st_size,sha256=sha))
 records.append(dict(uri=uri,revision=revision,root_relative=str(target.relative_to(a.models_root)),files=files))
result=dict(status='TEXT_ASSETS_READY',assets=records)
(a.work_root/'artifacts/fastwam-text-assets.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
