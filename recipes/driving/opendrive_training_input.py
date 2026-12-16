import argparse,copy,hashlib,json,os,pickle,random
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();r,m,d=a.work_root,a.models_root,a.data_root
import torch,numpy as np
from mmengine import Config
from transformers import AutoTokenizer
from drivevla.data_utils.nuscenes_llava_dataset import LLaVANuScenesDataset
from drivevla.data_utils.nuscenes_llava_datacollector import DataCollatorForLLaVANuScenesDataset
from drivevla.data_utils.build_llava_conversation import generate_user_message
from llava.train.train import DataArguments
np.int=int;np.float=float;np.bool=bool
record=json.loads((r/'artifacts/opendrive-prepared-input.json').read_text());fixture=Path(record['fixture_working_directory']);os.chdir(fixture)
source=r/'compat-sources/opendrivevla-torch25';cfg=Config.fromfile(str(source/'projects/configs/stage1_track_map/base_track_map.py'));dcfg=copy.deepcopy(cfg.data.test)
dcfg.update(data_root=str(fixture/'data/nuscenes'),ann_file=str(d/'prepared/opendrivevla/nuscenes-mini/publisher-mini-val-infos.pkl'),file_client_args=dict(backend='disk'))
for item in dcfg.pipeline:
 if item['type']=='LoadMultiViewImageFromFilesInCeph':item.update(file_client_args=dict(backend='disk'),img_root=str(fixture/'data/nuscenes'))
ptr=json.loads((r/'artifacts/opendrivevla-checkpoint.json').read_text());checkpoint=m/ptr['checkpoint_relative'];tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=False,local_files_only=True)
random.seed(42);np.random.seed(42);torch.manual_seed(42)
dataset=LLaVANuScenesDataset(tokenizer,DataArguments(data_path=None,lazy_preprocess=True,frames_upbound=32),dcfg,device=torch.device('cpu'),llava_train_mode=True,use_uniad_pth=False)
idx=record['sample_index'];sample=dataset[idx];assert sample['id'].startswith(record['sample_token'])
text=DataCollatorForLLaVANuScenesDataset(tokenizer=tokenizer,llava_train_mode=True)([{k:sample[k] for k in ['input_ids','labels']}])
vision=DataCollatorForLLaVANuScenesDataset(tokenizer=tokenizer,llava_test_mode=True)([dict(uniad_data=sample['uniad_data'])])['uniad_data']
removed=[]
for k in list(vision):
 if (k.startswith('gt_') and k not in ['gt_lane_labels','gt_lane_masks']) or k in ['sdc_planning','sdc_planning_mask']:removed.append(k);del vision[k]
vision['sdc_planning']=[None];vision['sdc_planning_mask']=[None]
batch={**text,'uniad_data':vision};mask=batch['labels'].ne(-100);assert mask.any() and (batch['labels'][mask]>=0).all()
target=generate_user_message(dataset.cached_nuscenes_data[record['sample_token']])[3];decoded=tokenizer.decode(batch['labels'][mask]);assert target in decoded,(target,decoded)
infer=torch.load(d/record['input_relative'],map_location='cpu',weights_only=False);ids=batch['input_ids'][0];prefix=infer['input_ids'][0];match=torch.equal(ids[:len(prefix)],prefix)
def desc(x):
 if isinstance(x,torch.Tensor):
  if x.is_floating_point():assert torch.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype))
 if isinstance(x,dict):return {k:desc(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [desc(v) for v in x]
 return str(type(x))
out=d/'prepared/opendrivevla-training/nuscenes-mini';out.mkdir(parents=True,exist_ok=True);file=out/'native-supervised-input.pt';torch.save(batch,file)
receipt=dict(status='RECONSTRUCTED_NATIVE_TRAINING_INPUT_PREPARED',scope='Native supervised text preparation + native recorded frozen-vision observation; not an official released training launcher',sample_token=record['sample_token'],scene=record['scene'],dataset_index=idx,fixture_relative=str(file.relative_to(d)),fixture_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),fixture_working_directory=str(fixture),supervised_tokens=int(mask.sum()),total_tokens=int(ids.numel()),expected_trajectory_target=target,supervised_decoded=decoded,native_inference_prefix_matches=match,inference_prefix_tokens=len(prefix),withheld_vision_target_keys=removed,batch=desc(batch))
(r/'artifacts/opendrive-training-input.json').write_text(json.dumps(receipt,indent=2)+chr(10));print(json.dumps(receipt),flush=True)
