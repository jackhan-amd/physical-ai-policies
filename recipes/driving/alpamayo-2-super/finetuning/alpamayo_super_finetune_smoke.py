import argparse,copy,inspect,json,math
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
import torch,numpy as np
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library('cublas')
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
from hydra import initialize_config_dir,compose
from hydra.utils import instantiate
from omegaconf import OmegaConf,open_dict
from transformers import TrainerCallback
from alpamayo2_sft import train_hf as native
from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super
from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
source=a.work_root/'sources/alpamayo-recipes/recipes/alpamayo2_sft'
checkpoint=a.models_root/json.loads((a.work_root/'artifacts/alpamayo-2-super-checkpoint.json').read_text())['checkpoint_relative']
data=a.data_root/'alpamayo-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb'
trained=a.models_root/'smoke-checkpoints/alpamayo-2-super'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
with initialize_config_dir(config_dir=str(source/'configs'),version_base=None):cfg=compose(config_name='sft_stage2_single_node_debug')
with open_dict(cfg):
 cfg.data.train_dataset.local_dir=str(data);cfg.data.val_dataset.local_dir=str(data)
 cfg.model.pretrained_model_name_or_path=str(checkpoint);cfg.model.attn_implementation='sdpa'
 cfg.trainer.deepspeed=None;cfg.trainer.warmup_steps=0;cfg.trainer.eval_strategy='no'
 cfg.trainer.max_steps=3;cfg.trainer.output_dir=str(trained);cfg.paths.output_dir=str(trained);cfg.trainer.run_name='instinct-native-expert-three-updates'
audit=dict(losses=[],updates=[],checkpoint_loads=[],native_example='sft_stage2_single_node_debug',prompt_scope='Provided Stage-2 expert-only profile; frozen released VLM, one camera/frame; no Stage-1 VLM tuning')
holder={}
original_from=Alpamayo2Super.from_pretrained.__func__
def checked_from(cls,*args,**kwargs):
 kwargs['output_loading_info']=True
 model,info=original_from(cls,*args,**kwargs)
 assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
 audit['checkpoint_loads'].append(dict(path=str(args[0]) if args else str(kwargs.get('pretrained_model_name_or_path')),all_keys_match=True))
 return model
Alpamayo2Super.from_pretrained=classmethod(checked_from)
def state_hashes(model):
 import hashlib
 values={}
 for name,tensor in model.state_dict().items():
  cpu=tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
  values[name]=dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(cpu).hexdigest())
 return values
class Audit(TrainerCallback):
 def on_train_begin(self,args,state,control,model=None,**kwargs):
  assert args.world_size==1 and not holder['trainer'].is_deepspeed_enabled
  assert all(v.device.type=='cuda' for v in model.parameters())
  assert all(not p.requires_grad for p in model.vlm.parameters()) and any(p.requires_grad for p in model.expert.parameters())
  assert all(name.startswith('expert.') for name,p in model.named_parameters() if p.requires_grad)
  torch.cuda.reset_peak_memory_stats()
  audit.update(trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),parameter_dtypes=sorted({str(v.dtype) for v in model.parameters()}),model_config=model.config.to_dict(),training_samples=len(holder['trainer'].train_dataset))
 def on_pre_optimizer_step(self,args,state,control,model=None,optimizer=None,**kwargs):
  params=[v for v in model.parameters() if v.grad is not None]
  assert params and all(v.grad.device.type=='cuda' and torch.isfinite(v.grad).all() for v in params)
  holder['probes']=[(v,v.detach().flatten()[:64].clone()) for v in params]
  holder['update']=dict(finite_gpu_gradients=len(params),learning_rates=[float(g['lr']) for g in optimizer.param_groups])
 def on_optimizer_step(self,args,state,control,model=None,**kwargs):
  assert all(torch.isfinite(v).all() for v in model.parameters())
  changed=sum(not torch.equal(before,v.detach().flatten()[:64]) for v,before in holder.pop('probes'));assert changed>0
  audit['updates'].append({**holder.pop('update'),'changed_parameter_probes':changed,'finite_gpu_weights':True})
  print('GPU_OPTIMIZER_UPDATE',len(audit['updates']),flush=True)
 def on_train_end(self,args,state,control,model=None,**kwargs):
  trainer=holder['trainer'];assert state.global_step==3 and len(audit['updates'])==3 and len(audit['losses'])==3
  saved=trained/'final_model';trainer.save_model(str(saved))
  # The native Trainer does not receive a processing_class; save its real assets explicitly.
  trainer.data_collator.data_processor.processor.save_pretrained(str(saved))
  model.tokenizer.save_pretrained(str(saved))
  assert (saved/'tokenizer_config.json').is_file() and (saved/'preprocessor_config.json').is_file()
  audit['saved_processing_assets']=sorted(p.name for p in saved.iterdir() if p.is_file() and p.suffix=='.json')
  expected=state_hashes(model)
  audit['training_memory']=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),total_device_bytes=props.total_memory,includes_audit_allocations=True)
  # Keep one 35.8B model resident on the GPU during the independent reload check.
  trainer.optimizer.state.clear()
  model.to('meta')
  import gc
  gc.collect();torch.cuda.empty_cache()
  fresh=TrainableAlpamayo2Super.from_pretrained(str(saved),dtype=torch.bfloat16,attn_implementation='sdpa',training_stage='expert',stage1_vlm_checkpoint_path=None).to('cuda').eval()
  # Training materializes three Fourier frequency buffers as FP32. HF dtype=BF16
  # casts them on reload; restore their saved dtype and bytes before the strict audit.
  from safetensors import safe_open
  index=json.loads((saved/'model.safetensors.index.json').read_text())['weight_map']
  restored=[]
  for key in ['expert.action_in_proj.sinus.0.freqs','expert.action_in_proj.sinus.1.freqs','expert.action_in_proj.timestep_fourier_encoder.freqs']:
   parent,name=key.rsplit('.',1);module=fresh.get_submodule(parent)
   assert name in module._buffers
   with safe_open(saved/index[key],framework='pt',device='cpu') as bundle:value=bundle.get_tensor(key)
   assert str(value.dtype)==expected[key]['dtype']
   module._buffers[name]=value.to('cuda')
   restored.append(dict(name=key,dtype=str(value.dtype),shape=list(value.shape)))
  audit['persistent_buffer_restore']=restored
  actual=state_hashes(fresh);assert expected==actual
  generation_cfg=copy.deepcopy(cfg.data.val_dataset);generation_cfg.preprocess.generation_mode=True
  generation_dataset=instantiate(generation_cfg,_partial_=True,_convert_='partial')(model_config=fresh.config)
  sample=generation_dataset[0]
  batch=trainer.data_collator([sample])
  def device(x):
   if isinstance(x,torch.Tensor):return x.to('cuda')
   if isinstance(x,dict):return {k:device(v) for k,v in x.items()}
   return x
  # This generation processor emits only the future-start anchor, never future labels.
  inputs=device(dict(tokenized_data=batch['tokenized_data'],**{k:v for k,v in batch['traj_data'].items() if k.startswith('ego_history')}))
  assert not any(k.startswith('ego_future') for k in inputs)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):xyz,rot,_=fresh.sample_trajectories_from_data(data=inputs,num_traj_samples=1,num_traj_sets=1,top_p=.98,temperature=.6,max_generation_length=256,diffusion_kwargs={'inference_step':10},return_extra=False)
  assert xyz.device.type=='cuda' and xyz.shape[-2:]==(64,3) and rot.shape[-3:]==(64,3,3)
  assert torch.isfinite(xyz).all() and torch.isfinite(rot).all()
  audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,config=OmegaConf.to_container(cfg,resolve=True),reload=dict(mode='Fresh native model from saved full Hugging Face checkpoint; complete-key audit and all logical state hashes match; previous training model released to meta for capacity',matching_state_tensors=len(actual),position_shape=list(xyz.shape),rotation_shape=list(rot.shape),finite=True,clip_id=sample['clip_id'],t0_us=int(sample['t0_us']),inference_input='Native generation-mode dataset sample: current image and ego history only; future targets excluded',checkpoint=str(saved)))
  (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+chr(10));print('SMOKE_PASS',flush=True)
original_trainer=native.Alpamayo2SuperTrainer
class AuditedTrainer(original_trainer):
 def __init__(self,*args,**kwargs):
  kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[Audit()]
  super().__init__(*args,**kwargs);holder['trainer']=self
 def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
  loss,out=super().compute_loss(model,inputs,return_outputs=True,num_items_in_batch=num_items_in_batch)
  assert loss.device.type=='cuda' and torch.isfinite(loss)
  metrics={k:float(out[k].detach()) for k in ['loss','future_traj_ce','others_ce'] if out.get(k) is not None}
  assert all(math.isfinite(v) for v in metrics.values());audit['losses'].append(metrics)
  print('NATIVE_GPU_LOSS',metrics,flush=True)
  return (loss,out) if return_outputs else loss
native.Alpamayo2SuperTrainer=AuditedTrainer
inspect.unwrap(native.train)(cfg)
