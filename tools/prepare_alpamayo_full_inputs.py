"""Prepare each Alpamayo model's own recorded PhysicalAI-AV example on CPU."""
import argparse,hashlib,importlib,inspect,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['work-root','models-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args()
os.environ.pop('HF_TOKEN',None);os.environ['HF_TOKEN_PATH']=str(Path.home()/'.cache/huggingface/token')
os.environ['HF_HOME']=str(a.models_root/'huggingface');os.environ['HF_HUB_CACHE']=str(a.data_root/'physical-ai-av/hub')
import torch
for ident,package,source in [('alpamayo-1.5','alpamayo1_5','alpamayo1.5'),('alpamayo-2-super','alpamayo2_super','alpamayo2')]:
 previous=a.work_root/f'artifacts/{ident}-input.json'
 if previous.exists():
  cached=json.loads(previous.read_text());cached_file=a.data_root/cached['input_relative']
  if cached_file.is_file() and hashlib.sha256(cached_file.read_bytes()).hexdigest()==cached['sha256']:
   print(json.dumps(cached),flush=True);continue
 module=importlib.import_module(package+'.load_physical_aiavdataset')
 clip=dict(clip_id='030c760c-ae38-49aa-9ad8-f5650a545d26',t0_us=5100000)
 if ident=='alpamayo-2-super':
  entry=json.loads((a.work_root/'sources/alpamayo2/examples/validation_samples.json').read_text())['samples'][0]
  assert entry['clip_id']==clip['clip_id'] and entry['t0_us']==clip['t0_us']
 load_kwargs=dict(clip)
 if ident=='alpamayo-2-super':load_kwargs['include_calibration']=False # Camera projection objects are unused by trajectory inference and cannot be pickled.
 data=module.load_physical_aiavdataset(**load_kwargs)
 if ident=='alpamayo-2-super':
  from alpamayo2_super.input_profiles import select_task_input
  data=select_task_input(data,'trajectory')
 dest=a.data_root/'prepared'/ident;dest.mkdir(parents=True,exist_ok=True);target=dest/'publisher-sample.pt';partial=target.with_suffix('.partial');torch.save(data,partial);partial.replace(target)
 receipt=dict(model=ident,clip=clip,loader_parameters=load_kwargs,input_relative=str(target.relative_to(a.data_root)),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),native_loader=package+'.load_physical_aiavdataset',loader_signature=str(inspect.signature(module.load_physical_aiavdataset)),loader_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),input_shapes={k:list(v.shape) for k,v in data.items() if isinstance(v,torch.Tensor)},status='DATA_READY')
 (a.work_root/f'artifacts/{ident}-input.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
