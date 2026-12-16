"""Audit three updates of the publisher's real-data OpenPI trainer."""
import argparse,dataclasses,gc,hashlib,importlib.util,json,os,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 for key in ['work-root','models-root','data-root','output']:p.add_argument('--'+key,type=Path,required=True)
 p.add_argument('--model',choices=['pi0','pi05'],default='pi0')
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 prefix='pi05' if a.model=='pi05' else 'openpi'
 data=json.loads((a.work_root/f'artifacts/{prefix}-finetune-assets.json').read_text())
 stats=json.loads((a.work_root/f'artifacts/{prefix}-finetune-stats.json').read_text())
 os.environ.update(HF_LEROBOT_HOME=str(a.data_root/data['lerobot_home_relative']),JAX_PLATFORMS='cpu',WANDB_MODE='disabled')
 sys.path.insert(0,str(a.work_root/'sources/openpi'))
 import torch,jax,safetensors.torch
 from openpi.training import config
 from openpi.models_pytorch import pi0_pytorch
 if a.model=='pi05':
  from lerobot.common.datasets import lerobot_dataset
  original_dataset_init=lerobot_dataset.LeRobotDataset.__init__
  def subset(dataset,repo_id,*args,**kwargs):
   assert repo_id==data['uri']
   kwargs.update(episodes=data['selected_episodes'],revision=data['revision'],root=a.data_root/data['dataset_relative'])
   original_dataset_init(dataset,repo_id,*args,**kwargs)
  lerobot_dataset.LeRobotDataset.__init__=subset
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.backends.cuda.preferred_blas_library('cublas')
 import faulthandler
 faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
 asset=json.loads((a.work_root/f'artifacts/{a.model}-checkpoint.json').read_text())
 base=a.models_root/asset['checkpoint_relative']/'pytorch-bfloat16'
 assert (base/'model.safetensors').is_file()
 config_name='pi05_libero' if a.model=='pi05' else 'pi0_aloha_sim'
 cfg=config.get_config(config_name)
 cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,dtype='float32',pytorch_compile_mode=None),pytorch_training_precision='float32',batch_size=1,num_workers=0,num_train_steps=3,log_interval=1,save_interval=3,wandb_enabled=False,resume=False,overwrite=False,exp_name=a.output.parent.name,assets_base_dir=str(a.work_root/stats['assets_base_relative']),checkpoint_base_dir=str(a.models_root/'smoke-checkpoints/openpi'),pytorch_weight_path=str(base))
 assert cfg.model.pi05==(a.model=='pi05')
 audit=dict(losses=[],updates=[],parameters_changed=False);holder={}
 native_class=pi0_pytorch.PI0Pytorch;original_forward=native_class.forward
 def checked_forward(model,*args,**kwargs):
  value=original_forward(model,*args,**kwargs)
  assert value.device.type=='cuda' and torch.isfinite(value).all()
  audit['losses'].append(float(value.detach().mean()))
  if 'observation' not in holder:holder['observation']=jax.tree.map(lambda x:x.detach().cpu(),args[0])
  return value
 native_class.forward=checked_forward
 original_init=native_class.__init__
 def checked_init(model,*args,**kwargs):original_init(model,*args,**kwargs);holder['model']=model
 native_class.__init__=checked_init
 native_adam=torch.optim.AdamW
 class CheckedAdamW(native_adam):
  def step(self,*args,**kwargs):
   params=[x for g in self.param_groups for x in g['params'] if x.grad is not None]
   assert params and all(x.device.type=='cuda' and x.grad.device.type=='cuda' and torch.isfinite(x.grad).all() for x in params)
   chosen=next(x for x in params if x.numel()<=1000000 and torch.count_nonzero(x.grad))
   name=next(n for n,x in holder['model'].named_parameters() if x is chosen)
   before=chosen.detach().clone();value=super().step(*args,**kwargs)
   assert all(torch.isfinite(x).all() for x in params)
   changed=not torch.equal(before,chosen.detach());audit['parameters_changed']|=changed
   holder.update(checked_name=name,checked_value=chosen.detach().cpu().clone())
   audit['updates'].append(dict(step=len(audit['updates'])+1,all_populated_gradients_finite=True,parameters_finite=True,checked_parameter=name,checked_parameter_changed=changed,learning_rates=[g['lr'] for g in self.param_groups]))
   print('NATIVE_OPTIMIZER_UPDATE',len(audit['updates']),changed,flush=True);return value
 torch.optim.AdamW=CheckedAdamW
 spec=importlib.util.spec_from_file_location('native_openpi_train',a.work_root/'sources/openpi/scripts/train_pytorch.py')
 native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
 start=time.perf_counter();native.init_logging();native.train_loop(cfg)
 assert len(audit['updates'])==3 and len(audit['losses'])==3 and audit['parameters_changed']
 model=holder['model'];audit['trainable_parameters']=sum(x.numel() for x in model.parameters() if x.requires_grad)
 audit['parameter_dtypes']=sorted({str(x.dtype) for x in model.parameters()});assert all(x.device.type=='cuda' for x in model.parameters())
 name=holder['checked_name'];reference=holder['checked_value'];obs=holder['observation']
 saved=cfg.checkpoint_dir/'3';assert (saved/'model.safetensors').is_file()
 holder.clear();del model;gc.collect();torch.cuda.empty_cache()
 torch.optim.AdamW=native_adam;native_class.forward=original_forward;native_class.__init__=original_init
 reloaded=native_class(cfg.model).to('cuda');missing,unexpected=safetensors.torch.load_model(reloaded,saved/'model.safetensors',strict=True,device='cuda')
 assert not missing and not unexpected
 assert torch.equal(dict(reloaded.named_parameters())[name].detach().cpu(),reference)
 reloaded.eval();obs=jax.tree.map(lambda x:x.to('cuda'),obs)
 with torch.inference_mode():actions=reloaded.sample_actions('cuda',obs,num_steps=10)
 assert actions.device.type=='cuda' and torch.isfinite(actions).all() and list(actions.shape)==[1,cfg.model.action_horizon,32]
 audit.update(status='FINE_TUNING_SMOKE_PASS',model=a.model,publisher_config=config_name,publisher_script='scripts/train_pytorch.py',source_commit='215abfb217dbac7d5f1273282331b9b1866c0479',device=props.name,architecture=props.gcnArchName,visible_gpus=1,backend='rocm',torch=torch.__version__,hip=torch.version.hip,dataset_revision=data['revision'],norm_stats=stats,base_checkpoint_manifest_sha256=asset['revision_sha256'],effective_config=dataclasses.asdict(cfg),optimizer_steps=3,strict_reload_clean=True,checked_parameter_reload_matches=True,reload_action_shape=list(actions.shape),reload_actions_finite=True,saved_checkpoint_relative=str(saved.relative_to(a.models_root)),diagnostic_total_wall_s=time.perf_counter()-start,convergence_evaluation='NOT_RUN',held_out_quality_evaluation='NOT_RUN',training_throughput_benchmark='NOT_RUN',optimizer_state_resume_evaluated=False)
 (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=str));print(json.dumps(audit,indent=2,default=str),flush=True)
 faulthandler.cancel_dump_traceback_later()

if __name__=='__main__':main()
