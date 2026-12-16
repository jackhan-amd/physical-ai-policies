"""Acquire the pinned real ALOHA example used by the native OpenPI trainer."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['work-root','models-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();os.environ.pop('HF_TOKEN',None)
os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download
uri='lerobot/aloha_sim_transfer_cube_human';revision='8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed'
target=a.data_root/'openpi-aloha'/revision/uri
snapshot_download(uri,repo_type='dataset',revision=revision,local_dir=target,max_workers=3)
records=[]
for file in sorted(target.rglob('*')):
 if not file.is_file() or '.cache' in file.relative_to(target).parts:continue
 with file.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 records.append(dict(file=file.relative_to(target).as_posix(),bytes=file.stat().st_size,sha256=digest))
info=json.loads((target/'meta/info.json').read_text())
assert info['codebase_version'].startswith('v2.') and info['total_episodes']>0
result=dict(status='DATA_READY',uri=uri,revision=revision,dataset_relative=str(target.relative_to(a.data_root)),lerobot_home_relative=str(target.parent.parent.relative_to(a.data_root)),metadata=info,files=records)
out=a.work_root/'artifacts/openpi-finetune-assets.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(status=result['status'],revision=revision,episodes=info['total_episodes'],frames=info['total_frames'],files=len(records))))
