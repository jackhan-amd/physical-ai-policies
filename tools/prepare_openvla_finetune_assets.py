"""Acquire the publisher's native LIBERO-spatial RLDS training example."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args()
os.environ.pop('HF_TOKEN',None)
os.environ.update(HF_HOME=str(a.models_root/'huggingface'),HF_HUB_DISABLE_PROGRESS_BARS='1')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download,HfApi
rev='6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551'
relative=Path('openvla-libero-rlds')/rev
root=a.data_root/relative
snapshot_download('openvla/modified_libero_rlds',repo_type='dataset',revision=rev,allow_patterns=['libero_spatial_no_noops/**','README.md'],local_dir=root,max_workers=3)
info=json.loads((root/'libero_spatial_no_noops/1.0.0/dataset_info.json').read_text())
publisher_files=set(HfApi().list_repo_files('openvla/modified_libero_rlds',repo_type='dataset',revision=rev))
files=[]
for path in sorted(root.rglob('*')):
 if path.is_file() and path.relative_to(root).as_posix() in publisher_files:
  hasher=hashlib.sha256()
  with path.open('rb') as stream:
   for block in iter(lambda:stream.read(8*1024*1024),b''):hasher.update(block)
  sha=hasher.hexdigest()
  files.append(dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=sha))
record=dict(status='DATA_READY',model='openvla',uri='openvla/modified_libero_rlds',revision=rev,data_root_relative=relative.as_posix(),dataset_name='libero_spatial_no_noops',dataset_info=info,files=files)
out=a.work_root/'artifacts/openvla-finetune-assets.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(record,indent=2)+chr(10))
print(json.dumps(dict(status='DATA_READY',files=len(files),bytes=sum(x['bytes'] for x in files),splits=info.get('splits'))),flush=True)
