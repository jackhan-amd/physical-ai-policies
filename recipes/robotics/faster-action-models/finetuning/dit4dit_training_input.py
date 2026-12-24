"""Check recorded inputs through the publisher loader, without model execution."""
import argparse,hashlib,json,os,tempfile
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','data-root','asset-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
from dit4dit_training_config import build_config
cfg,data=build_config(a,a.output)
import numpy as np,torch
from accelerate import Accelerator
from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset,collate_fn
Accelerator(cpu=True)
np.random.seed(42);torch.manual_seed(42)
dataset=get_vla_dataset(cfg.datasets.vla_data)
dataset.save_dataset_statistics(a.output/'dataset_statistics.json')
def describe(x):
 if isinstance(x,torch.Tensor):
  assert torch.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 if isinstance(x,np.ndarray):
  if np.issubdtype(x.dtype,np.number):assert np.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest())
 if isinstance(x,dict):return {k:describe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [describe(v) for v in x]
 if isinstance(x,(str,int,float,bool)) or x is None:return x
 return str(type(x))
sample=dataset[0]
record=dict(status='NATIVE_INPUT_PREPARED',data_mix=cfg.datasets.vla_data.data_mix,config=__import__('omegaconf').OmegaConf.to_container(cfg,resolve=True),sample=describe(sample))
(a.output/'input.json').write_text(json.dumps(record,indent=2)+chr(10))
print(json.dumps(record['sample']),flush=True)
print('NATIVE_INPUT_PREPARED',flush=True)
