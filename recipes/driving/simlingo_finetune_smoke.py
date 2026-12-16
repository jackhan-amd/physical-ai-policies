import argparse,hashlib,inspect,json,math,os,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
source=a.work_root/'sources/simlingo';sys.path.insert(0,str(source))
os.chdir(a.work_root/'fixtures/simlingo')
import hydra,numpy as np,torch,pytorch_lightning as pl
from omegaconf import OmegaConf,open_dict
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library('cublas')
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
assets=json.loads((a.work_root/'artifacts/simlingo-model-assets.json').read_text())
backbone=json.loads((a.work_root/'artifacts/internvl2-1b-model-assets.json').read_text())
prepared=json.loads((a.work_root/'artifacts/simlingo-prepared-input.json').read_text())
checkpoint=a.models_root/assets['storage_relative']/'simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt'
trained=a.models_root/'smoke-checkpoints/simlingo'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
audit=dict(losses=[],updates=[],checkpoint_loads=[],scope='Recorded driving supervision only; no VQA, commentary or dreamer examples')
holder={}
@hydra.main(version_base=None,config_path=None,config_name=None)
def run(_):
 from simlingo_training import train as native
 cfg=OmegaConf.load(a.models_root/assets['storage_relative']/'simlingo/.hydra/config.yaml')
 with open_dict(cfg):
  cfg.gpus=1;cfg.strategy='auto';cfg.precision='bf16-mixed';cfg.checkpoint=str(checkpoint);cfg.resume=False;cfg.resume_path=None
  cfg.max_steps=3;cfg.max_epochs=3;cfg.debug=False;cfg.val_every_n_epochs=1000
  cfg.model.vision_model.use_global_img=cfg.data_module.use_global_img
  cfg.model.vision_model.variant=str(a.models_root/backbone['storage_relative']);cfg.model.language_model.variant=cfg.model.vision_model.variant
  cfg.data_module.batch_size=1;cfg.data_module.num_workers=0
  cfg.data_module.dreamer_dataset=None;cfg.data_module.qa_dataset=None;cfg.data_module.insteval_dataset=None
  cfg.data_module.train_partitions=None;cfg.data_module.train_partitions_dreamer=None
  cfg.data_module.base_dataset.update(dict(data_path='',bucket_path='',use_qa=False,use_commentary=False,img_augmentation=False,img_shift_augmentation=False,use_town13=False))
 original_instantiate=native.hydra.utils.instantiate
 def instantiate(config,*args,**kwargs):
  if str(config.get('_target_','')).endswith('.DataModule'):
   kwargs['encoder_variant']='OpenGVLab/InternVL2-1B'
  return original_instantiate(config,*args,**kwargs)
 native.hydra.utils.instantiate=instantiate
 original_logging=native.setup_logging
 def source_logging(config):
  current=os.getcwd()
  try:os.chdir(source);return original_logging(config,save_folder=str(a.output))
  finally:os.chdir(current)
 native.setup_logging=source_logging
 original_load=torch.nn.Module.load_state_dict
 def checked_load(model,state,*args,**kwargs):
  result=original_load(model,state,*args,**kwargs)
  if type(model).__name__=='DrivingModel':
   assert not result.missing_keys and not result.unexpected_keys,result
   current=model.state_dict()
   for key,value in state.items():assert torch.equal(current[key].detach().cpu(),value.detach().cpu().to(current[key].dtype)),key
   holder['loaded']=True;audit['checkpoint_loads'].append(dict(state_tensors=len(state),all_keys_and_cast_values_match=True))
  return result
 torch.nn.Module.load_state_dict=checked_load
 class Audit(pl.Callback):
  def on_fit_start(self,trainer,model):
   assert holder.get('loaded') and trainer.num_devices==1 and all(v.device.type=='cuda' for v in model.parameters())
   audit.update(trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),parameter_dtypes=sorted({str(v.dtype) for v in model.parameters()}))
  def on_after_backward(self,trainer,model):
   params=[v for v in model.parameters() if v.grad is not None]
   assert params and all(v.grad.device.type=='cuda' and torch.isfinite(v.grad).all() for v in params)
   holder['gradients']=len(params)
  def on_before_optimizer_step(self,trainer,model,optimizer):
   holder['probes']=[(v,v.detach().flatten()[:64].clone()) for v in model.parameters() if v.requires_grad]
   holder['lrs']=[float(g['lr']) for g in optimizer.param_groups]
  def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
   loss=outputs['loss'];assert loss.device.type=='cuda' and torch.isfinite(loss)
   assert all(torch.isfinite(v).all() for v in model.parameters())
   changed=sum(not torch.equal(before,v.detach().flatten()[:64]) for v,before in holder.pop('probes'));assert changed>0
   audit['losses'].append(float(loss.detach()));audit['updates'].append(dict(finite_gpu_gradients=holder['gradients'],changed_parameter_probes=changed,finite_gpu_weights=True,learning_rates=holder.pop('lrs')))
   print('NATIVE_GPU_UPDATE',len(audit['updates']),audit['losses'][-1],flush=True)
  def on_fit_end(self,trainer,model):
   assert trainer.global_step==3 and len(audit['updates'])==3
   saved=trained/'final.ckpt';trainer.save_checkpoint(str(saved))
   payload=torch.load(saved,map_location='cpu',weights_only=False)
   name,param=next((n,v) for n,v in model.named_parameters() if v.requires_grad)
   before=param.detach().clone()
   with torch.no_grad():param.zero_()
   result=model.load_state_dict(payload['state_dict'],strict=True);assert not result.missing_keys and not result.unexpected_keys
   assert torch.equal(before,param)
   for key,value in payload['state_dict'].items():assert torch.equal(model.state_dict()[key].detach().cpu(),value),key
   model.to('cuda').eval();assert all(v.device.type=='cuda' for v in model.parameters())
   path=a.data_root/prepared['input_relative'];assert hashlib.sha256(path.read_bytes()).hexdigest()==prepared['input_sha256']
   inputs=torch.load(path,map_location='cpu',weights_only=False)
   def device(x):
    if isinstance(x,torch.Tensor):return x.to('cuda')
    if hasattr(x,'_fields'):return type(x)(*[device(v) for v in x])
    if isinstance(x,dict):return {k:device(v) for k,v in x.items()}
    if isinstance(x,list):return [device(v) for v in x]
    if isinstance(x,tuple):return tuple(device(v) for v in x)
    return x
   inputs=device(inputs)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):waypoints,route,language=model(inputs)
   assert waypoints.device.type=='cuda' and torch.isfinite(waypoints).all() and torch.isfinite(route).all()
   assert tuple(waypoints.shape)==(1,10,2) and tuple(route.shape)==(1,20,2)
   audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,lightning=pl.__version__,config=OmegaConf.to_container(cfg,resolve=True),reload=dict(checkpoint=str(saved),mode='Native full Lightning state dict into same model after parameter perturbation',checked_parameter=name,matching_state_tensors=len(payload['state_dict']),exact_restoration=True,inference_input='Previously reviewed recorded observation with native inference prompt; training labels excluded',waypoint_shape=list(waypoints.shape),route_shape=list(route.shape),finite=True))
   (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=str)+chr(10));print('SMOKE_PASS',flush=True)
 original_trainer=native.Trainer
 def trainer(*args,**kwargs):
  callbacks=[x for x in kwargs.get('callbacks',[]) if type(x).__name__!='VisualiseCallback']
  for item in callbacks:
   if isinstance(item,pl.callbacks.ModelCheckpoint):item.dirpath=str(trained/'native-checkpoints')
  kwargs.update(max_steps=3,limit_val_batches=0,num_sanity_val_steps=0,enable_model_summary=False,callbacks=callbacks+[Audit()])
  return original_trainer(*args,**kwargs)
 native.Trainer=trainer
 inspect.unwrap(native.main)(cfg)
sys.argv=[__file__,'hydra.run.dir='+str(a.output/'hydra'),'hydra.output_subdir=null']
run()
