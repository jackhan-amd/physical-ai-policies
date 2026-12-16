"""Audit three updates through the publisher DiT4DiT/DeepSpeed trainer."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','asset-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
from dit4dit_training_config import build_config
trained=a.models_root/'smoke-checkpoints/dit4dit'/a.output.parent.name
cfg,data=build_config(a,trained)
import numpy as np,torch
from omegaconf import OmegaConf
from DiT4DiT.training import train as native
from DiT4DiT.model.checkpointing import load_model_checkpoint
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
os.environ['WANDB_MODE']='disabled'
torch.backends.cuda.preferred_blas_library('cublas')
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
audit=dict(losses=[],optimizer_calls=[],checkpoint_loads=[],seed=42)
holder={}
original_load=torch.nn.Module.load_state_dict
def checked_load(model,state,*args,**kwargs):
 result=original_load(model,state,*args,**kwargs)
 # The public full model checkpoint must cover the current architecture exactly.
 if type(model).__name__=='DiT4DiT':
  assert not result.missing_keys and not result.unexpected_keys,result
  current=model.state_dict()
  for name,tensor in state.items():assert torch.equal(current[name].detach().cpu(),tensor.detach().cpu().to(current[name].dtype)),name
  audit['checkpoint_loads'].append(dict(module=type(model).__name__,tensors=len(state),all_values_match=True))
 return result
torch.nn.Module.load_state_dict=checked_load
original_pretrained=native.VLATrainer.load_pretrained_backbones
def checked_pretrained(model,path=None,reload_modules=None):
 assert path and not reload_modules
 result=original_pretrained(model,path,reload_modules)
 assert audit['checkpoint_loads'],'Released model was not loaded completely'
 holder['released_loaded']=True
 return result
native.VLATrainer.load_pretrained_backbones=staticmethod(checked_pretrained)
original_prepare=native.VLATrainer.prepare_training
def checked_prepare(trainer):
 original_prepare(trainer)
 assert holder.get('released_loaded')
 assert trainer.accelerator.num_processes==1 and trainer.accelerator.distributed_type.value=='DEEPSPEED'
 assert trainer.accelerator.state.deepspeed_plugin.deepspeed_config['zero_optimization']['stage']==2
 core=trainer.accelerator.unwrap_model(trainer.model)
 assert all(v.device.type=='cuda' for v in core.parameters())
 holder.update(trainer=trainer,core=core)
 audit.update(trainable_parameters=sum(v.numel() for v in core.parameters() if v.requires_grad),total_parameters=sum(v.numel() for v in core.parameters()),parameter_dtypes=sorted({str(v.dtype) for v in core.parameters()}),distribution='Native Accelerate DeepSpeed ZeRO2, one GPU')
 print('NATIVE_TRAINING_ON_GPU',audit['trainable_parameters'],flush=True)
native.VLATrainer.prepare_training=checked_prepare
original_adamw=torch.optim.AdamW.step
def checked_adamw(optimizer,*args,**kwargs):
 params=[v for g in optimizer.param_groups for v in g['params'] if v.grad is not None]
 assert params and all(v.device.type=='cuda' and v.grad.device.type=='cuda' for v in params)
 assert all(torch.isfinite(v.grad).all() for v in params)
 probes=[v.detach().flatten()[:4096].clone() for v in params]
 lrs=[float(g['lr']) for g in optimizer.param_groups]
 value=original_adamw(optimizer,*args,**kwargs)
 assert all(torch.isfinite(v).all() for v in params)
 changed=sum(not torch.equal(before,v.detach().flatten()[:4096]) for before,v in zip(probes,params))
 assert changed>0,'No checked optimizer weight changed'
 audit['optimizer_calls'].append(dict(gpu_gradient_tensors=len(params),finite_gradients=True,finite_parameters=True,changed_parameter_probes=changed,learning_rates=lrs))
 print('GPU_OPTIMIZER_CALL',len(audit['optimizer_calls']),flush=True)
 return value
torch.optim.AdamW.step=checked_adamw
original_step=native.VLATrainer._train_step
def checked_step(trainer,batch,*args,**kwargs):
 assert holder.get('released_loaded')
 if 'observation' not in holder:
  first=batch[0]
  # Inference receives only current cameras/state/instruction, never future frames or labels.
  holder['observation']={'image':[first['image'][0].clone()], 'state':copy.deepcopy(first['state']),'lang':first['lang']}
  audit['first_input']=dict(image_frames=len(first['image']),image_shapes=[list(x.shape) for x in first['image']],action_shape=list(first['action'].shape),state_shape=list(first['state'].shape),action_mask_true=int(first['action_mask'].sum()),language=first['lang'])
 calls_before=len(audit['optimizer_calls'])
 metrics=original_step(trainer,batch,*args,**kwargs)
 calls=len(audit['optimizer_calls'])-calls_before
 assert calls>0
 metrics['audited_optimizer_calls']=calls
 assert all(math.isfinite(float(v)) for v in metrics.values())
 audit['losses'].append({k:float(v) for k,v in metrics.items()})
 print('NATIVE_LOSS',audit['losses'][-1],flush=True)
 return metrics
native.VLATrainer._train_step=checked_step
original_finalize=native.VLATrainer._finalize_training
def checked_finalize(trainer):
 original_finalize(trainer)
 assert trainer.completed_steps==3 and len(audit['losses'])==3 and sum(int(x['audited_optimizer_calls']) for x in audit['losses'])==len(audit['optimizer_calls'])
 core=trainer.accelerator.unwrap_model(trainer.model)
 saved=trained/'final_model/pytorch_model.pt'
 assert saved.is_file()
 param_name,param=next((n,v) for n,v in core.named_parameters() if v.requires_grad and v.numel()>0)
 before=param.detach().clone()
 with torch.no_grad():param.fill_(0)
 payload=torch.load(saved,map_location='cpu',weights_only=True,mmap=True)
 load_model_checkpoint(core,payload,strict_full=True)
 assert torch.equal(before,param)
 del payload
 audit['reload']=dict(mode='native full loader into the same core after parameter perturbation',parameter=param_name,exact_restoration=True,checkpoint=str(saved))
 core.eval()
 for target in [core.backbone_interface.extractor.transformer,core.action_model.model]:
  disable=getattr(target,'disable_gradient_checkpointing',None)
  if callable(disable):disable()
 audit['inference_gradient_checkpointing']=False
 with torch.inference_mode():out=core.predict_action(examples=[holder['observation']])['normalized_actions']
 assert out.shape==(1,8,8) and np.isfinite(out).all(),out.shape
 audit['reloaded_inference']=dict(shape=list(out.shape),dtype=str(out.dtype),finite=True,denoising_steps=int(core.action_model.num_inference_timesteps),input='First real training observation, current frame/state/instruction only')
 audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,config=OmegaConf.to_container(cfg,resolve=True),data_revisions=[dict(uri=x['uri'],revision=x['revision']) for x in data['datasets']])
 (a.output/'result.json').write_text(json.dumps(audit,indent=2)+chr(10))
 print('SMOKE_PASS',flush=True)
native.VLATrainer._finalize_training=checked_finalize
native.main(cfg)
