"""Audit the publisher's single-GPU FastWAM training loop on recorded video."""
import argparse,hashlib,json,math,random,time
from pathlib import Path

def digest(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
 p=argparse.ArgumentParser()
 for name in ['work-root','models-root','data-root','asset-root','output']:p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 from fastwam_training_config import build_config
 trained=a.models_root/'smoke-checkpoints/fastwam'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
 cfg,data,text=build_config(a,trained)
 import numpy as np,torch
 from omegaconf import OmegaConf
 from fastwam import runtime
 from fastwam.trainer import Wan22Trainer
 from fastwam.models.wan22.fastwam import FastWAM
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42);np.random.seed(42);random.seed(42)
 import faulthandler
 faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
 audit=dict(losses=[],updates=[],checkpoint_loads=[],parameters_changed=False);holder={}
 original_module_load=torch.nn.Module.load_state_dict
 def module_load(model,*args,**kwargs):
  result=original_module_load(model,*args,**kwargs)
  assert not result.missing_keys and not result.unexpected_keys,result
  audit['checkpoint_loads'].append(type(model).__name__);return result
 torch.nn.Module.load_state_dict=module_load
 original_checkpoint=FastWAM.load_checkpoint
 def checked_checkpoint(model,path,*args,**kwargs):
  payload=original_checkpoint(model,path,*args,**kwargs)
  assert 'mot' in payload and payload['mot']
  if model.proprio_encoder is not None:assert payload.get('proprio_encoder')
  if Path(path).resolve()==Path(cfg.resume).resolve():holder['released_weights_restored']=True
  return payload
 FastWAM.load_checkpoint=checked_checkpoint
 original_init=Wan22Trainer.__init__
 def checked_init(trainer,*args,**kwargs):
  original_init(trainer,*args,**kwargs)
  assert trainer.accelerator.num_processes==1 and trainer.accelerator.distributed_type.value=='NO'
  core=trainer.accelerator.unwrap_model(trainer.model)
  assert holder.get('released_weights_restored') and all(x.device.type=='cuda' for x in core.parameters())
  # Honor the requested eager mode for the otherwise unconditional VAE graph wrapper.
  core._vae_encode_compiled=core.vae.model.encode
  holder.update(trainer=trainer,core=core)
  audit.update(distribution='Native Accelerator NO, one GPU',eager_vae_binding=True,trainable_parameters=sum(x.numel() for x in core.parameters() if x.requires_grad),parameter_dtypes=sorted({str(x.dtype) for x in core.parameters()}))
  print('NATIVE_TRAINING_ON_GPU',audit['trainable_parameters'],flush=True)
 Wan22Trainer.__init__=checked_init
 original_loss=FastWAM.training_loss
 def checked_loss(model,sample,*args,**kwargs):
  assert holder.get('released_weights_restored'),'Training before released-weight restoration is forbidden'
  if 'sample' not in holder:
   holder['sample']={k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v for k,v in sample.items()}
   audit['first_input']={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in sample.items() if isinstance(v,torch.Tensor)}
   audit['first_prompt']=sample.get('prompt')
  value=original_loss(model,sample,*args,**kwargs);loss,metrics=value
  assert loss.device.type=='cuda' and torch.isfinite(loss)
  metrics={k:float(v.detach() if isinstance(v,torch.Tensor) else v) for k,v in metrics.items()};assert all(math.isfinite(v) for v in metrics.values())
  audit['losses'].append(dict(loss=float(loss.detach()),metrics=metrics));return value
 FastWAM.training_loss=checked_loss
 original_step=torch.optim.AdamW.step
 def checked_step(optimizer,*args,**kwargs):
  params=[x for group in optimizer.param_groups for x in group['params'] if x.grad is not None]
  assert params and all(x.device.type=='cuda' and x.grad.device.type=='cuda' and torch.isfinite(x.grad).all() for x in params)
  chosen=next(x for x in params if x.numel()<=1000000 and torch.count_nonzero(x.grad))
  name=next(n for n,x in holder['core'].named_parameters() if x is chosen)
  previous=chosen.detach().clone();value=original_step(optimizer,*args,**kwargs)
  assert all(torch.isfinite(x).all() for x in params)
  changed=not torch.equal(previous,chosen.detach());audit['parameters_changed']|=changed
  holder.update(checked_name=name,checked_parameter=chosen,checked_reference=chosen.detach().cpu().clone())
  audit['updates'].append(dict(step=len(audit['updates'])+1,gradient_tensors=len(params),all_populated_gradients_finite=True,updated_parameters_finite=True,checked_parameter=name,checked_parameter_changed=changed,learning_rates=[g['lr'] for g in optimizer.param_groups]))
  print('NATIVE_OPTIMIZER_UPDATE',len(audit['updates']),changed,flush=True);return value
 torch.optim.AdamW.step=checked_step
 start=time.perf_counter();base_sha=digest(cfg.resume)
 runtime.run_training(cfg)
 trainer=holder['trainer'];core=holder['core'];assert trainer.global_step==3 and len(audit['updates'])==3 and len(audit['losses'])==3 and audit['parameters_changed']
 assert all(x.device.type=='cuda' and torch.isfinite(x).all() for x in core.parameters())
 saved=Path(trainer.weights_dir)/'step_000003.pt';assert saved.is_file()
 parameter=holder['checked_parameter'];reference=holder['checked_reference']
 assert torch.equal(parameter.detach().cpu(),reference)
 with torch.no_grad():parameter.reshape(-1)[0].add_(1)
 assert not torch.equal(parameter.detach().cpu(),reference)
 core.load_checkpoint(str(saved),optimizer=None)
 assert torch.equal(parameter.detach().cpu(),reference)
 sample=holder['sample'];image=sample['video'][:,:,0].to('cuda',dtype=core.torch_dtype)
 proprio=sample.get('proprio')
 if proprio is not None:
  if proprio.ndim==3:proprio=proprio[:,0]
  proprio=proprio.to('cuda')
 with torch.inference_mode():
  result=core.infer_action(prompt=None,input_image=image,action_horizon=int(sample['action'].shape[1]),proprio=proprio,context=sample['context'].to('cuda'),context_mask=sample['context_mask'].to('cuda'),num_inference_steps=2,seed=42,rand_device='cpu',compile_action_infer=False)
 actions=result['action'];array=actions.detach().float().cpu().numpy() if isinstance(actions,torch.Tensor) else np.asarray(actions)
 assert list(array.shape)==[32,7] and np.isfinite(array).all()
 audit.update(status='FINE_TUNING_SMOKE_PASS',model='fastwam',source_commit='a5fa73101988870e51f04fe1e7be5da56dda3841',native_source_path='FastWAM/src/fastwam',publisher_example='FastWAM/scripts/train.py task=libero_uncond_2cam224_1e-4 data=libero_2cam_lerobot_v30',device=props.name,architecture=props.gcnArchName,visible_gpus=1,device_total_bytes=props.total_memory,backend='rocm',torch=torch.__version__,hip=torch.version.hip,base_checkpoint_sha256=base_sha,effective_config=OmegaConf.to_container(cfg,resolve=True),dataset_revision=data['revision'],text_cache_origin=text['publisher_script'],optimizer_steps=3,strict_reload_clean=True,reload_mode='Native full weight reload into same core after explicit checked-parameter perturbation',checked_parameter_reload_matches=True,reload_input='First real training observation: first video frame, current proprio and recorded-task text context; no future targets',reload_action_shape=list(array.shape),reload_actions_finite=True,saved_checkpoint_relative=str(saved.relative_to(a.models_root)),diagnostic_total_wall_s=time.perf_counter()-start,convergence_evaluation='NOT_RUN',held_out_quality_evaluation='NOT_RUN',training_throughput_benchmark='NOT_RUN',optimizer_state_resume_evaluated=False)
 (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=str));print(json.dumps(audit,indent=2,default=str),flush=True)
 trainer.accelerator.end_training();faulthandler.cancel_dump_traceback_later()

if __name__=='__main__':main()
