import argparse,ast,hashlib,json,os,sys
from collections.abc import Mapping
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();os.environ['NUPLAN_MAPS_ROOT']=str(a.data_root/'nuplan-maps/v1.1/nuplan-maps-v1.0');src=a.work_root/'sources/autovla';sys.path[:0]=[str(src),str(src/'navsim')]
import torch,yaml
from transformers import AutoProcessor
from dataset_utils.preprocessing.nuplan_dataset import NuplanCoTAnnotationDataset,CAM_LIST
from dataset_utils.sft_dataset import SFTDataset,DataCollator
case=json.loads((a.work_root/'artifacts/openscene-mini-recorded-case.json').read_text());raw=a.data_root/case['case_relative']/'openscene-v1.1'
root=a.data_root/'prepared/autovla-training'/case['revision'];root.mkdir(parents=True,exist_ok=True)
for n,t in [('navsim_logs',raw/'meta_datas'),('sensor_blobs',raw/'sensor_blobs')]:
 link=root/n
 if not link.exists():link.symlink_to(t,target_is_directory=True)
scene_filter=dict(_target_='navsim.common.dataclasses.SceneFilter',num_history_frames=4,num_future_frames=10,frame_interval=14,max_scenes=1,log_names=[case['selected_log']])
f=root/'scene-filter.yaml';f.write_text(yaml.safe_dump(scene_filter))
backbone=json.loads((a.work_root/'artifacts/autovla-backbone-model-assets.json').read_text());base=a.models_root/backbone['storage_relative']
processor=AutoProcessor.from_pretrained(base,use_fast=True)
cfg=yaml.safe_load((src/'config/dataset/qwen2.5-vl-72B-nuplan.yaml').read_text());cfg.update(dataset_path=str(root/'placeholder/mini'),scene_filter=str(f))
dataset=NuplanCoTAnnotationDataset(cfg,processor);assert len(dataset)==1
sample=dataset[0]
# Execute the publisher's pure No-CoT serializer without importing its unused Waymo stack.
serializer=src/'tools/preprocessing/nocot_sample_generation.py';tree=ast.parse(serializer.read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='process_sample');ns={'torch':torch,'CAM_LIST':CAM_LIST};exec(compile(ast.Module(body=[function],type_ignores=[]),str(serializer),'exec'),ns)
token,record=ns['process_sample'](sample,'nuplan');folder=root/'native-json';folder.mkdir(exist_ok=True);(folder/(token+'.json')).write_text(json.dumps(record,indent=2))
modelcfg=yaml.safe_load((src/'config/training/qwen2.5-vl-3B-mix-sft.yaml').read_text());modelcfg['model'].update(use_cot=False,pretrained_model_path=str(base),codebook_cache_path=str(src/'codebook_cache/agent_vocab.pkl'))
sft=SFTDataset(dict(json_dataset_path=[str(folder)],sensor_data_path=[str(root/'sensor_blobs/mini')]),modelcfg['model'],processor,using_cot=False)
item=sft[0];batch=DataCollator(processor=processor,ignore_index=-100,assistant_id=modelcfg['model']['tokens']['assistant_id'])([item])
def desc(x):
 if isinstance(x,torch.Tensor):
  assert torch.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 if isinstance(x,Mapping):return {k:desc(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [desc(v) for v in x]
 if isinstance(x,(str,int,float,bool)) or x is None:return x
 return str(type(x))
receipt=dict(status='NATIVE_INPUT_PREPARED',dataset_revision=case['revision'],log=case['selected_log'],token=token,recorded_trajectory=record['gt_trajectory'],native_json_root=str(folder),sensor_root=str(root/'sensor_blobs/mini'),config=modelcfg,batch=desc(batch),no_cot_serializer_sha256=hashlib.sha256(serializer.read_bytes()).hexdigest())
(a.work_root/'artifacts/autovla-training-input.json').write_text(json.dumps(receipt,indent=2)+chr(10));print('NATIVE_INPUT_PREPARED',json.dumps(receipt['batch']),flush=True)
