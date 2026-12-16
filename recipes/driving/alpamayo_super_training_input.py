import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args()
from hydra import initialize_config_dir,compose
from hydra.utils import instantiate
from omegaconf import OmegaConf,open_dict
from alpamayo2_super.config import Alpamayo2SuperConfig
source=a.work_root/'sources/alpamayo-recipes/recipes/alpamayo2_sft'
checkpoint=a.models_root/json.loads((a.work_root/'artifacts/alpamayo-2-super-checkpoint.json').read_text())['checkpoint_relative']
root=a.data_root/'alpamayo-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb'
with initialize_config_dir(config_dir=str(source/'configs'),version_base=None):cfg=compose(config_name='sft_stage2_single_node_debug')
with open_dict(cfg):
 cfg.data.train_dataset.local_dir=str(root);cfg.data.val_dataset.local_dir=str(root)
 cfg.model.pretrained_model_name_or_path=str(checkpoint);cfg.model.attn_implementation='sdpa'
 cfg.trainer.max_steps=3;cfg.trainer.warmup_steps=0;cfg.trainer.deepspeed=None;cfg.trainer.eval_strategy='no'
config=Alpamayo2SuperConfig.from_pretrained(checkpoint)
config._name_or_path=str(checkpoint)
dataset=instantiate(cfg.data.train_dataset,_partial_=True,_convert_='partial')(model_config=config)
collator=instantiate(cfg.data.collator,_partial_=True,_convert_='partial')(model_config=config)
sample=dataset[0];batch=collator([sample])
import numpy as np,torch
def desc(x):
 if isinstance(x,torch.Tensor):
  assert torch.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 if isinstance(x,np.ndarray):
  if np.issubdtype(x.dtype,np.number):assert np.isfinite(x).all()
  return dict(shape=list(x.shape),dtype=str(x.dtype))
 if isinstance(x,dict):return {k:desc(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [desc(v) for v in x]
 if isinstance(x,(str,int,float,bool)) or x is None:return x
 return str(type(x))
record=dict(status='NATIVE_INPUT_PREPARED',samples=len(dataset),config=OmegaConf.to_container(cfg,resolve=True),sample=desc(sample),batch=desc(batch))
(a.work_root/'artifacts/alpasuper-training-input.json').write_text(json.dumps(record,indent=2)+chr(10));print(json.dumps(record),flush=True)
