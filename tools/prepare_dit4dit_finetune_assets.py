"""Acquire the four publisher LIBERO suites and its unchanged modality schema."""
import argparse,concurrent.futures,hashlib,json,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();os.environ.pop('HF_TOKEN',None)
os.environ.update(HF_HOME=str(a.models_root/'huggingface'),HF_HUB_DISABLE_PROGRESS_BARS='1')
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import snapshot_download
pins=[('object','15657dac2ad1c01b4e94bf54ab0493b46a8d63f9'),('goal','222cf888ed360fad0a5f983748c1cc40743d43e7'),('spatial','bf14d6258218d12c2e3c1a3b9922e163cdf6455d'),('10','e1a223d30b896c1613f270a2bfc63d382b3de7e1')]
source=a.work_root/'sources/faster-action-models';commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip();assert commit=='a5fa73101988870e51f04fe1e7be5da56dda3841'
schema_path=source/'DiT4DiT/examples/LIBERO/train_files/modality.json';schema_bytes=schema_path.read_bytes();schema_sha=hashlib.sha256(schema_bytes).hexdigest()
group=hashlib.sha256(json.dumps(pins).encode()).hexdigest()[:16];root=a.data_root/'dit4dit-libero'/group;root.mkdir(parents=True,exist_ok=True)
def acquire(item):
 suite,revision=item;name='libero_'+suite+'_no_noops_1.0.0_lerobot';uri='IPEC-COMMUNITY/'+name;target=root/name
 snapshot_download(uri,repo_type='dataset',revision=revision,local_dir=target,max_workers=3)
 info=json.loads((target/'meta/info.json').read_text());features=info['features']
 assert info['codebase_version']=='v2.1' and features['observation.state']['shape']==[8] and features['action']['shape']==[7]
 for key in ['observation.images.image','observation.images.wrist_image']:assert features[key]['shape']==[256,256,3] and features[key]['dtype']=='video'
 modality=target/'meta/modality.json'
 if modality.exists():assert json.loads(modality.read_text())==json.loads(schema_bytes)
 else:modality.write_bytes(schema_bytes)
 files=[]
 for file in sorted(target.rglob('*')):
  if not file.is_file() or '.cache' in file.relative_to(target).parts:continue
  with file.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
  files.append(dict(file=file.relative_to(target).as_posix(),bytes=file.stat().st_size,sha256=sha))
 result=dict(uri=uri,revision=revision,directory=name,metadata=info,files=files,publisher_modality_sha256=schema_sha)
 print(json.dumps(dict(status='SUITE_READY',uri=uri,revision=revision,episodes=info['total_episodes'],frames=info['total_frames'],files=len(files))),flush=True);return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:datasets=list(pool.map(acquire,pins))
result=dict(status='DATA_READY',model='dit4dit',source_commit=commit,data_mix='libero_all',native_loader_branch='v2.0',on_disk_codebase_version='v2.1',data_root_relative=str(root.relative_to(a.data_root)),publisher_modality_source='DiT4DiT/examples/LIBERO/train_files/modality.json',publisher_modality_sha256=schema_sha,datasets=datasets,scope='Original four-suite publisher mixture; unchanged observations/actions and publisher schema; native stats_gr00t calculation remains separate')
(a.work_root/'artifacts/dit4dit-finetune-assets.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(status=result['status'],datasets=len(datasets),episodes=sum(x['metadata']['total_episodes'] for x in datasets),frames=sum(x['metadata']['total_frames'] for x in datasets))),flush=True)
