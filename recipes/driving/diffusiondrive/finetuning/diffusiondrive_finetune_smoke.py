"""Audit the native NAVSIM Lightning trainer on one recorded training scene."""
import argparse,inspect,json,math,os,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
os.environ.update(NAVSIM_EXP_ROOT=str(a.output),NAVSIM_DEVKIT_ROOT=str(a.work_root/'sources/diffusiondrive'),OPENSCENE_DATA_ROOT=str(a.data_root),NUPLAN_MAPS_ROOT=str(a.data_root/'nuplan-maps/v1.1/nuplan-maps-v1.0'))
sys.path.insert(0,str(a.work_root/'sources/diffusiondrive'))
import numpy as np,torch,pytorch_lightning as pl
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf,open_dict
from navsim.planning.script import run_training as native
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library('cublas')
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
data=json.loads((a.work_root/'artifacts/diffusiondrive-training-input.json').read_text())
assets=json.loads((a.work_root/'artifacts/diffusiondrive-model-assets.json').read_text())
backbone=json.loads((a.work_root/'artifacts/resnet34-model-assets.json').read_text())
anchor=json.loads((a.work_root/'artifacts/diffusiondrive-anchors.json').read_text())
checkpoint=a.models_root/assets['storage_relative']/'diffusiondrive_navsim_88p1_PDMS'
trained=a.models_root/'smoke-checkpoints/diffusiondrive'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
with initialize_config_dir(config_dir=str(a.work_root/'sources/diffusiondrive/navsim/planning/script/config/training'),version_base=None):cfg=compose(config_name='default_training',overrides=['agent=diffusiondrive_agent','train_test_split=mini'])
with open_dict(cfg):
 cfg.output_dir=str(trained);cfg.seed=42;cfg.cache_path=str(a.data_root/data['cache_relative']);cfg.use_cache_without_dataset=True;cfg.force_cache_computation=False
 cfg.train_logs=[data['log']];cfg.val_logs=[data['log']]
 cfg.agent.config.bkb_path=str(a.models_root/backbone['storage_relative']/'model.safetensors');cfg.agent.config.plan_anchor_path=str(a.models_root/anchor['storage_relative']);cfg.agent.checkpoint_path=str(checkpoint)
 cfg.dataloader.params.batch_size=1;cfg.dataloader.params.num_workers=0;cfg.dataloader.params.prefetch_factor=None
 cfg.trainer.params.update(dict(max_steps=3,max_epochs=3,devices=1,strategy='auto',precision='bf16-mixed',limit_val_batches=0,num_sanity_val_steps=0,logger=False,enable_checkpointing=False,enable_model_summary=False,default_root_dir=str(trained)))
audit=dict(losses=[],loss_components=[],updates=[],checkpoint_loads=[],native_input=data)
holder={}
# Torch removed a logging-only argument used by the pinned native scheduler.
original_lrinit=torch.optim.lr_scheduler._LRScheduler.__init__
if 'verbose' not in inspect.signature(original_lrinit).parameters:
 def scheduler_compat(self,optimizer,last_epoch=-1,verbose=False):original_lrinit(self,optimizer,last_epoch=last_epoch)
 torch.optim.lr_scheduler._LRScheduler.__init__=scheduler_compat
 audit['scheduler_compatibility']='Ignore the removed logging-only verbose argument; preserve native WarmupCosLR state/math'
original_torch_load=torch.load
def checked_torch_load(path,*args,**kwargs):
 if isinstance(path,(str,Path)) and Path(path).resolve()==checkpoint.resolve():kwargs['weights_only']=False
 return original_torch_load(path,*args,**kwargs)
torch.load=checked_torch_load
original_module_load=torch.nn.Module.load_state_dict
def checked_module_load(model,state,*args,**kwargs):
 result=original_module_load(model,state,*args,**kwargs)
 if type(model).__name__=='TransfuserAgent':
  assert not result.missing_keys and not result.unexpected_keys,result
  for key,value in state.items():assert torch.equal(model.state_dict()[key].detach().cpu(),value.detach().cpu().to(model.state_dict()[key].dtype)),key
  holder['released_loaded']=True;audit['checkpoint_loads'].append(dict(module=type(model).__name__,state_tensors=len(state),all_keys_and_values_match=True))
 return result
torch.nn.Module.load_state_dict=checked_module_load
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
original_loss=TransfuserAgent.compute_loss
def checked_loss(agent,*args,**kwargs):
 result=original_loss(agent,*args,**kwargs)
 metrics={k:float(v.detach()) if isinstance(v,torch.Tensor) else float(v) for k,v in result.items() if v is not None}
 assert all(math.isfinite(v) for v in metrics.values())
 audit['loss_components'].append(metrics)
 return result
TransfuserAgent.compute_loss=checked_loss
def jsonsafe(value):
 if isinstance(value,dict):return {str(k):jsonsafe(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [jsonsafe(v) for v in value]
 if isinstance(value,np.ndarray):return value.tolist()
 if value is None or isinstance(value,(str,int,float,bool)):return value
 return str(value)
class Audit(pl.Callback):
 def on_fit_start(self,trainer,module):
  assert holder.get('released_loaded') and trainer.num_devices==1
  assert all(v.device.type=='cuda' for v in module.parameters())
  audit['trainable_parameters']=sum(v.numel() for v in module.parameters() if v.requires_grad)
  audit['parameter_dtypes']=sorted({str(v.dtype) for v in module.parameters()})
  audit['effective_model_config']=jsonsafe({name:getattr(module.agent._config,name) for name in dir(module.agent._config) if not name.startswith('_') and not callable(getattr(module.agent._config,name))})
 def on_train_batch_start(self,trainer,module,batch,batch_idx):
  if 'features' not in holder:holder['features']={k:v.detach().clone() for k,v in batch[0].items()}
 def on_after_backward(self,trainer,module):
  gradients=[v.grad for v in module.parameters() if v.grad is not None]
  assert gradients and all(v.device.type=='cuda' and torch.isfinite(v).all() for v in gradients)
  holder['gradients']=len(gradients)
 def on_before_optimizer_step(self,trainer,module,optimizer):
  holder['probes']=[(v,v.detach().flatten()[:64].clone()) for v in module.parameters() if v.requires_grad]
 def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
  loss=outputs['loss'] if isinstance(outputs,dict) else outputs
  assert torch.isfinite(loss) and loss.device.type=='cuda'
  params=[v for v in module.parameters() if v.requires_grad];assert all(torch.isfinite(v).all() for v in params)
  changed=sum(not torch.equal(before,v.detach().flatten()[:64]) for v,before in holder.pop('probes'))
  assert changed>0
  audit['losses'].append(float(loss.detach()));audit['updates'].append(dict(finite_gpu_gradients=holder['gradients'],changed_parameter_probes=changed,finite_gpu_parameters=True,learning_rates=[float(g['lr']) for g in trainer.optimizers[0].param_groups]))
  print('NATIVE_GPU_UPDATE',len(audit['updates']),audit['losses'][-1],flush=True)
 def on_fit_end(self,trainer,module):
  assert trainer.global_step==3 and len(audit['updates'])==3
  saved=trained/'final.ckpt';trainer.save_checkpoint(saved)
  payload=original_torch_load(saved,map_location='cpu',weights_only=False)
  name,param=next((n,v) for n,v in module.named_parameters() if v.requires_grad)
  before=param.detach().clone()
  with torch.no_grad():param.zero_()
  result=module.load_state_dict(payload['state_dict'],strict=True);assert not result.missing_keys and not result.unexpected_keys
  assert torch.equal(before,param)
  for key,value in payload['state_dict'].items():assert torch.equal(module.state_dict()[key].detach().cpu(),value),key
  # Lightning has torn down its strategy before this callback; restore GPU placement.
  module.to('cuda:0').eval()
  assert all(v.device.type=='cuda' for v in module.parameters())
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out=module.agent(holder['features'])['trajectory']
  assert tuple(out.shape)==(1,8,3) and torch.isfinite(out).all()
  audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,lightning=pl.__version__,config=OmegaConf.to_container(cfg,resolve=True),reload=dict(checkpoint=str(saved),mode='Native Lightning state dict into same module after explicit parameter perturbation',parameter=name,matching_state_tensors=len(payload['state_dict']),exact_restoration=True,inference_shape=list(out.shape),inference_input='Recorded current camera/lidar/status features only; all future targets excluded',finite=True))
  (a.output/'result.json').write_text(json.dumps(audit,indent=2)+chr(10));print('SMOKE_PASS',flush=True)
original_trainer=native.pl.Trainer
def checked_trainer(*args,**kwargs):kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[Audit()];return original_trainer(*args,**kwargs)
native.pl.Trainer=checked_trainer
inspect.unwrap(native.main)(cfg)
