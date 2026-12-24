"""Validate the native recorded-video training input before allocating a GPU."""
import argparse,hashlib,json,random
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 for name in ['work-root','models-root','data-root','asset-root']:p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 from fastwam_training_config import build_config
 cfg,data,text=build_config(a,a.work_root/'artifacts/fastwam-training-input')
 import numpy as np,torch
 from hydra.utils import instantiate
 from omegaconf import OmegaConf
 torch.manual_seed(42);np.random.seed(42);random.seed(42)
 from fastwam.utils import misc
 Path(cfg.output_dir).mkdir(parents=True,exist_ok=True);misc.register_work_dir(cfg.output_dir)
 dataset=instantiate(cfg.data.train);sample=dataset[0];tensors={k:v for k,v in sample.items() if isinstance(v,torch.Tensor)}
 assert tensors and all(v.device.type=='cpu' and torch.isfinite(v).all() for v in tensors.values())
 assert list(sample['video'].shape)==[3,9,224,448] and list(sample['action'].shape)==[32,7]
 records={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in tensors.items()}
 result=dict(status='NATIVE_INPUT_PREPARED',gpu_execution='NOT_RUN',dataset_length=len(dataset),dataset_revision=data['revision'],native_config=OmegaConf.to_container(cfg,resolve=True),sample_index=0,tensors=records,video_range=[float(sample['video'].min()),float(sample['video'].max())],prompt=sample.get('prompt'),text_cache_origin=text['publisher_script'])
 (a.work_root/'artifacts/fastwam-training-input.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
