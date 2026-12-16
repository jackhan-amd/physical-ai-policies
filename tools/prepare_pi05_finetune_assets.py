"""Acquire one recorded episode from the official OpenPI LIBERO dataset."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['work-root','models-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();os.environ.pop('HF_TOKEN',None);os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download
uri='physical-intelligence/libero';revision='a4336d589d589045d1c56423ffdf3b88a0e19b1f'
target=a.data_root/'openpi-libero'/revision/uri
snapshot_download(uri,repo_type='dataset',revision=revision,local_dir=target,allow_patterns=['meta/*','README.md','data/chunk-000/episode_000000.parquet'],max_workers=3)
files=[]
for file in sorted(target.rglob('*')):
 if not file.is_file() or '.cache' in file.relative_to(target).parts:continue
 with file.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 files.append(dict(file=file.relative_to(target).as_posix(),bytes=file.stat().st_size,sha256=digest))
meta=json.loads((target/'meta/info.json').read_text());episodes=[json.loads(x) for x in (target/'meta/episodes.jsonl').read_text().splitlines()]
episode=next(x for x in episodes if x['episode_index']==0);assert episode['length']>=64
result=dict(status='DATA_READY',uri=uri,revision=revision,dataset_relative=str(target.relative_to(a.data_root)),lerobot_home_relative=str(target.parent.parent.relative_to(a.data_root)),selected_episodes=[0],selected_episode_metadata=episode,original_metadata=meta,files=files,scope='Native real episode subset only; original metadata and labels preserved')
(a.work_root/'artifacts/pi05-finetune-assets.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(status=result['status'],revision=revision,selected_episode=episode,files=len(files))),flush=True)
