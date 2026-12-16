"""Stage bounded publisher driving inputs and checkpoints for serving smokes."""
import argparse
import json
import os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--models-root',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
p.add_argument('--only',action='append')
a=p.parse_args()
os.environ.pop('HF_TOKEN',None)
os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ.setdefault('HF_TOKEN_PATH',str(Path.home()/'.cache/huggingface/token'))
from huggingface_hub import HfApi,snapshot_download
api=HfApi()
assets=[
 ('model','autovla-backbone','Qwen/Qwen2.5-VL-3B-Instruct','66285546d2b821cf421d4f5eb2576359d3770cd3',None),
 ('model','internvl2-1b','OpenGVLab/InternVL2-1B','0d75ccd166b1d0b79446ae6c5d1a4a667f1e6187',None),
 ('model','resnet34','timm/resnet34.a1_in1k','0e8757122c4c09b15fb9300c0fd09b3fe89e28bf',['config.json','model.safetensors','pytorch_model.bin']),
 ('model','diffusiondrive','hustvl/DiffusionDrive','8e3cc29cfdb5aa1a4c0818012f9a250d5153bc71',
  ['README.md','diffusiondrive_navsim_88p1_PDMS']),
 ('model','simlingo','RenzKa/simlingo','26c7c89e797d4e25bbf640013317af8da26a5454',
  ['README.md','simlingo/.hydra/config.yaml','simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt']),
 ('dataset','openscene-mini','OpenDriveLab/OpenScene','a76f840b65e972bc45e56c2adced897498e9a026',
  ['README.md','openscene-v1.1/openscene_metadata_mini.tgz','openscene-v1.1/openscene_sensor_mini_0-31.json',
   'openscene-v1.1/openscene_sensor_mini_camera/openscene_sensor_mini_camera_5.tgz',
   'openscene-v1.1/openscene_sensor_mini_lidar/openscene_sensor_mini_lidar_5.tgz']),
 ('dataset','simlingo','RenzKa/simlingo','796abab62acaddb6183d0d01c9b43a622c5c58c8',
  ['LICENSE','README.md','data_simlingo_lb1_split_routes_training_VehicleTurningRoute_chunk_002.tar.gz']),
]
receipts=[]
for kind,name,repo,rev,include in assets:
    if a.only and name not in a.only:
        continue
    if not rev:
        records=json.loads((a.work_root/'artifacts/serving-asset-inventory.json').read_text())
        candidate=next((v for v in records if v['model']==name),None)
        rev=candidate['revision'] if candidate else api.model_info(repo).sha
    info=api.repo_info(repo,repo_type=kind,revision=rev,files_metadata=True)
    target=(a.models_root/'checkpoints' if kind=='model' else a.data_root)/name/rev
    snapshot_download(repo,repo_type=kind,revision=rev,local_dir=target,allow_patterns=include,max_workers=2)
    receipt=dict(name=name,kind=kind,uri=repo,revision=rev,files=include,
                 storage_relative=str(target.relative_to(a.models_root if kind=='model' else a.data_root)),
                 status='SNAPSHOT_READY',quality_evaluation='NOT_RUN')
    receipts.append(receipt)
    (a.work_root/'artifacts'/f'{name}-{kind}-assets.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)
(a.work_root/'artifacts/driving-serving-assets.json').write_text(json.dumps(receipts,indent=2))
