import argparse,copy,hashlib,json,os,runpy,sys
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root','output']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
os.environ['NUPLAN_MAPS_ROOT']=str(a.data_root/'nuplan-maps/v1.1/nuplan-maps-v1.0')
src=a.work_root/'sources/autovla';sys.path[:0]=[str(src),str(src/'navsim')]
import torch,yaml,numpy as np,pytorch_lightning as pl
from dataset_utils.sft_dataset import SFTDataset
import models.autovla as native
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42)
receipt=json.loads((a.work_root/'artifacts/autovla-training-input.json').read_text());cfg=copy.deepcopy(receipt['config'])
cfg['training'].update(batch_size=1,num_workers=0,epochs=3,accumulate_grad_batches=1,train_sample_size=None)
cfg['inference'].update(batch_size=1,num_workers=0)
for split in ['train','val']:cfg['data'][split]=dict(json_dataset_path=[receipt['native_json_root']],sensor_data_path=[receipt['sensor_root']])
fixture=a.work_root/'fixtures/autovla-training';(fixture/'config').mkdir(parents=True,exist_ok=True);(fixture/'config/instinct.yaml').write_text(yaml.safe_dump(cfg))
trained=a.models_root/'smoke-checkpoints/autovla'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
ptr=json.loads((a.work_root/'artifacts/autovla-checkpoint.json').read_text());checkpoint=a.models_root/ptr['checkpoint_relative']/'AutoVLA_PDMS_89.ckpt'
holder={};audit=dict(losses=[],updates=[],effective_config=cfg)
base=native.SFTAutoVLA
class ReleasedSFT(base):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)['state_dict']
  info=self.load_state_dict(state,strict=True);assert not info.missing_keys and not info.unexpected_keys
  assert all(torch.equal(v.detach().cpu(),state[k].to(v.dtype)) for k,v in self.state_dict().items())
  audit['released_state_tensors']=len(state);holder['model']=self
 def training_step(self,batch,*args,**kwargs):
  loss=super().training_step(batch);assert loss.device.type=='cuda' and torch.isfinite(loss)
  audit['losses'].append(float(loss.detach()));return loss
native.SFTAutoVLA=ReleasedSFT
class Audit(pl.Callback):
 def on_train_start(self,trainer,model):
  assert trainer.world_size==1 and all(v.device.type=='cuda' for v in model.parameters())
  audit.update(trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),parameter_dtypes=sorted({str(v.dtype) for v in model.parameters()}))
 def on_before_optimizer_step(self,trainer,model,optimizer):
  params=[v for v in model.parameters() if v.grad is not None];assert params and all(v.grad.device.type=='cuda' and torch.isfinite(v.grad).all() for v in params)
  holder['probes']=[(v,v.detach().flatten()[:64].clone()) for v in params];holder['update']=dict(finite_gpu_gradients=len(params),learning_rates=[float(g['lr']) for g in optimizer.param_groups])
 def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
  assert all(torch.isfinite(v).all() for v in model.parameters())
  changed=sum(not torch.equal(v.detach().flatten()[:64],before) for v,before in holder.pop('probes'));assert changed>0
  audit['updates'].append({**holder.pop('update'),'changed_parameter_probes':changed,'finite_gpu_weights':True});print('GPU_OPTIMIZER_UPDATE',trainer.global_step,flush=True)
 def on_train_end(self,trainer,model):
  assert trainer.global_step==3 and len(audit['updates'])==3 and len(audit['losses'])==3
  trainer.save_checkpoint(trained/'final.ckpt',weights_only=True)
original_trainer=pl.Trainer
class BoundedTrainer(original_trainer):
 def __init__(self,*args,**kwargs):
  kwargs.update(devices=1,num_nodes=1,strategy='auto',precision='bf16-mixed',max_steps=3,max_epochs=3,accumulate_grad_batches=1,limit_val_batches=0,num_sanity_val_steps=0,callbacks=[Audit()],logger=False,enable_checkpointing=False,enable_model_summary=False)
  super().__init__(*args,**kwargs);holder['trainer']=self
pl.Trainer=BoundedTrainer
os.chdir(fixture);sys.argv=[str(src/'tools/run_sft.py'),'--config','instinct','--seed','42'];runpy.run_path(str(src/'tools/run_sft.py'),run_name='__main__')
model=holder['model'];saved=torch.load(trained/'final.ckpt',map_location='cpu',weights_only=False,mmap=True)['state_dict'];name,param=next((n,v) for n,v in model.named_parameters() if v.requires_grad)
with torch.no_grad():param.flatten()[0].add_(1)
assert not torch.equal(model.state_dict()[name],saved[name])
info=model.load_state_dict(saved,strict=True);assert not info.missing_keys and not info.unexpected_keys and all(torch.equal(v.detach().cpu(),saved[k]) for k,v in model.state_dict().items())
matching=len(saved);del saved
model=model.to('cuda').eval();model.autovla.device='cuda:0'
from transformers import AutoProcessor
processor=AutoProcessor.from_pretrained(cfg['model']['pretrained_model_path'],use_fast=True)
dataset=SFTDataset(cfg['data']['train'],cfg['model'],processor,using_cot=False);record=json.loads(next(Path(receipt['native_json_root']).glob('*.json')).read_text());features={}
for builder in dataset._agent.get_feature_builders():features.update(builder.compute_features(record))
features={k:features[k] for k in ['images','vehicle_velocity','vehicle_acceleration','driving_command']}
features['sensor_data_path']=receipt['sensor_root'];assert not any(k.startswith('gt_') or 'trajectory' in k for k in features)
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):trajectory,text=model.autovla.predict(features)
assert trajectory.shape[0]==10 and torch.isfinite(trajectory).all()
audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip,reload=dict(mode='Full native Lightning weights into same model after explicit parameter perturbation',matching_state_tensors=matching,exact=True,finite=True,trajectory_shape=list(trajectory.shape),input='Native feature builders from recorded camera history and vehicle state; future targets excluded'))
(a.output/'result.json').write_text(json.dumps(audit,indent=2)+chr(10));print('SMOKE_PASS',flush=True)
