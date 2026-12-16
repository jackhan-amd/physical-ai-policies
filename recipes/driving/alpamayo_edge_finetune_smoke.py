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
from alpamayo2edge_sft import train_hf as native
from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge
source=a.work_root/'sources/alpamayo-recipes/recipes/alpamayo2edge_sft'
checkpoint=a.models_root/'checkpoints/alpamayo2-edge/b92b6aa326bd3e2235db28f248ad5a30b5890e64'
data=a.data_root/'alpamayo-training/33f9bf447ed3bcb7d545ce13f4226f824214fafb'
trained=a.models_root/'smoke-checkpoints/alpamayo2-edge'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
with initialize_config_dir(config_dir=str(source/'configs'),version_base=None):cfg=compose(config_name='sft_joint_single_node_debug')
with open_dict(cfg):
 cfg.data.train_dataset.local_dir=str(data);cfg.data.val_dataset.local_dir=str(data)
 cfg.model.pretrained_model_name_or_path=str(checkpoint)
 cfg.trainer.max_steps=3;cfg.trainer.output_dir=str(trained);cfg.paths.output_dir=str(trained);cfg.trainer.run_name='instinct-native-joint-three-updates'
audit=dict(losses=[],updates=[],checkpoint_loads=[],native_example='sft_joint_single_node_debug',prompt_scope='Provided trajectory-only adaptation; one camera/frame; no navigation or CoT supervision')
holder={}
original_from=TrainableAlpamayo2Edge.from_pretrained
def checked_from(cls,*args,**kwargs):
 assert kwargs.get('require_complete_weights') is True
 model=original_from(*args,**kwargs)
 audit['checkpoint_loads'].append(dict(path=str(args[0]) if args else str(kwargs.get('pretrained_model_name_or_path')),require_complete_weights=True))
 return model
TrainableAlpamayo2Edge.from_pretrained=classmethod(checked_from)
class Audit(TrainerCallback):
 def on_train_begin(self,args,state,control,model=None,**kwargs):
  assert args.world_size==1 and not holder['trainer'].is_deepspeed_enabled
  assert all(v.device.type=='cuda' for v in model.parameters())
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
  fresh=TrainableAlpamayo2Edge.from_pretrained(str(saved),dtype=torch.float32,attn_implementation='sdpa',training_stage='joint',require_complete_weights=True).to('cuda').eval()
  expected=model.state_dict();actual=fresh.state_dict();assert expected.keys()==actual.keys()
  for key in expected:assert torch.equal(expected[key],actual[key]),key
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
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):xyz,rot,_=fresh.sample_trajectories_from_data(data=inputs,num_traj_samples=1,num_traj_sets=1,diffusion_kwargs={'inference_step':10})
  assert xyz.device.type=='cuda' and xyz.shape[-2:]==(64,3) and rot.shape[-3:]==(64,3,3)
  assert torch.isfinite(xyz).all() and torch.isfinite(rot).all()
  audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,config=OmegaConf.to_container(cfg,resolve=True),reload=dict(mode='Fresh native trainable model from saved Hugging Face checkpoint, complete-weight check',matching_state_tensors=len(actual),position_shape=list(xyz.shape),rotation_shape=list(rot.shape),finite=True,clip_id=sample['clip_id'],t0_us=int(sample['t0_us']),inference_input='Native generation-mode dataset sample: current image and ego history only; future targets excluded',checkpoint=str(saved)))
  (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+chr(10));print('SMOKE_PASS',flush=True)
original_trainer=native.Alpamayo2EdgeTrainer
class AuditedTrainer(original_trainer):
 def __init__(self,*args,**kwargs):
  kwargs['callbacks']=list(kwargs.get('callbacks') or [])+[Audit()]
  super().__init__(*args,**kwargs);holder['trainer']=self
 def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
  loss,out=super().compute_loss(model,inputs,return_outputs=True,num_items_in_batch=num_items_in_batch)
  assert loss.device.type=='cuda' and torch.isfinite(loss)
  metrics={k:float(out[k].detach()) for k in ['loss','vlm_ce','expert_diffusion','future_traj_ce','others_ce'] if out.get(k) is not None}
  assert all(math.isfinite(v) for v in metrics.values());audit['losses'].append(metrics)
  print('NATIVE_GPU_LOSS',metrics,flush=True)
  return (loss,out) if return_outputs else loss
native.Alpamayo2EdgeTrainer=AuditedTrainer
inspect.unwrap(native.train)(cfg)
