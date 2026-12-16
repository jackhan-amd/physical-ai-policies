"""Compute native ALOHA normalization statistics for a bounded OpenPI smoke."""
import argparse,dataclasses,hashlib,json,os,runpy,sys
from pathlib import Path
def main():
 p=argparse.ArgumentParser()
 for key in ['work-root','models-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
 p.add_argument('--max-frames',type=int,default=512)
 p.add_argument('--model',choices=['pi0','pi05'],default='pi0')
 a=p.parse_args();assert a.max_frames>=32
 prefix='pi05' if a.model=='pi05' else 'openpi'
 config_name='pi05_libero' if a.model=='pi05' else 'pi0_aloha_sim'
 receipt=json.loads((a.work_root/f'artifacts/{prefix}-finetune-assets.json').read_text())
 os.environ['HF_LEROBOT_HOME']=str(a.data_root/receipt['lerobot_home_relative'])
 os.environ['JAX_PLATFORMS']='cpu'
 sys.path.insert(0,str(a.work_root/'sources/openpi'))
 from openpi.training import config
 if a.model=='pi05':
  from lerobot.common.datasets import lerobot_dataset
  original_init=lerobot_dataset.LeRobotDataset.__init__
  def subset(dataset,repo_id,*args,**kwargs):
   assert repo_id==receipt['uri']
   kwargs.update(episodes=receipt['selected_episodes'],revision=receipt['revision'],root=a.data_root/receipt['dataset_relative'])
   original_init(dataset,repo_id,*args,**kwargs)
  lerobot_dataset.LeRobotDataset.__init__=subset
 original=config.get_config
 cfg=dataclasses.replace(original(config_name),batch_size=32,num_workers=2,assets_base_dir=str(a.work_root/f'artifacts/{prefix}-finetune/assets'))
 config.get_config=lambda name:cfg
 from scripts import compute_norm_stats as native
 native.main(config_name,max_frames=a.max_frames)
 path=cfg.assets_dirs/receipt['uri']/'norm_stats.json'
 with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
 result=dict(status='NORM_STATS_READY',config=config_name,dataset_revision=receipt['revision'],max_frames=a.max_frames,batch_size=32,num_workers=2,assets_base_relative=str(Path(cfg.assets_base_dir).relative_to(a.work_root)),norm_stats_relative=str(path.relative_to(a.work_root)),sha256=digest,publisher_script='scripts/compute_norm_stats.py',scope='Bounded normalization subset for execution smoke; not a quality-evaluation protocol')
 (a.work_root/f'artifacts/{prefix}-finetune-stats.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
