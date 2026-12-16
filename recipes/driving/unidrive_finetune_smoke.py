import argparse,copy,hashlib,json,os,random,sys
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root','output']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();r,m,d=a.work_root,a.models_root,a.data_root;a.output.mkdir(parents=True,exist_ok=True)
source=r/'compat-sources/unidrivevla-torch25/nuScenes';sys.path.insert(0,str(source));os.chdir(r/'fixtures/unidrive-training')
import torch,numpy as np,mmcv,flash_attn,triton
from mmcv.parallel import DataContainer
from mmcv.runner import HOOKS,Hook,BaseRunner
from mmcv.runner.checkpoint import save_checkpoint
from mmdet.models import build_detector
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.apis.train import custom_train_model
np.int=int
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.cuda.set_device(0);torch.distributed.init_process_group('nccl');assert torch.distributed.get_world_size()==1
torch.backends.cuda.preferred_blas_library('cublas');random.seed(42);np.random.seed(42);torch.manual_seed(42)
receipt=json.loads((r/'artifacts/unidrive-training-input.json').read_text());cfg=mmcv.Config.fromfile(str(r/'artifacts/unidrive-input/checkpoint-config.py'));assets=json.loads((r/'artifacts/unidrive-constructor-assets.json').read_text())
cfg.model.planning_head.pretrained_path=str(m/assets['vlm_relative']);cfg.model.planning_head.occworld_vae_path=str(m/assets['vae_relative'])
anchors=json.loads((r/'artifacts/unidrive-input/learned-anchor-assets.json').read_text());decoder=cfg.model.planning_head.unified_decoder_cfg
for item in anchors:
 file=r/'artifacts/unidrive-input'/Path(item['constructor_asset']).name;assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
 if item['parameter'].endswith('det_instance_bank.anchor'):decoder.det_instance_bank.anchor=str(file)
 elif item['parameter'].endswith('map_instance_bank.anchor'):decoder.map_instance_bank.anchor=str(file)
 elif item['parameter'].endswith('motion_anchor'):decoder.motion_anchor=str(file)
trained=m/'smoke-checkpoints/unidrivevla'/a.output.parent.name;trained.mkdir(parents=True,exist_ok=True)
cfg.work_dir=str(trained);cfg.data.train=receipt['dataset_config'];cfg.data.samples_per_gpu=1;cfg.data.workers_per_gpu=0;cfg.gpu_ids=[0];cfg.seed=42;cfg.device='cuda';cfg.local_rank=0
cfg.runner=dict(type='IterBasedRunner',max_iters=3);cfg.workflow=[('train',1)];cfg.resume_from=None;cfg.load_from=None;cfg.checkpoint_config=None;cfg.log_config=dict(interval=1,hooks=[dict(type='TextLoggerHook')])
cfg.deepspeed=True;cfg.deepspeed_config=json.loads((source/'zero_configs/adam_zero1_bf16.json').read_text());cfg.deepspeed_config.update(train_batch_size=1,train_micro_batch_size_per_gpu=1,gradient_accumulation_steps=1)
assert not cfg.deepspeed_config['zero_optimization'].get('offload_optimizer') and not cfg.deepspeed_config['zero_optimization'].get('offload_param')
print('BUILDING_NATIVE_TRAINING_MODEL',flush=True);model=build_detector(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
ptr=json.loads((r/'artifacts/unidrivevla-checkpoint.json').read_text());checkpoint=m/ptr['checkpoint_relative']/'UniDriveVLA_Stage3_Nuscenes_2B.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)['module']
info=model.load_state_dict(state,strict=True);assert not info.missing_keys and not info.unexpected_keys
assert all(torch.equal(v.detach().cpu(),state[k].to(v.dtype)) for k,v in model.state_dict().items());initial_count=len(state);del state
# Keep the original annotations intact for native future/history target construction.
from unidrive_selected_scene import SelectedNativeScene
base_dataset=build_dataset(cfg.data.train);dataset=SelectedNativeScene(base_dataset,receipt['sample_index']);assert base_dataset.data_infos[receipt['sample_index']]['token']==receipt['sample_token'];model.CLASSES=base_dataset.CLASSES
holder={};audit=dict(updates=[],native_losses=[],initial_state_tensors=initial_count,initial_strict_cast_values_match=True,training_sample=receipt['sample_token'])
def hashes(module):
 return {k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in module.state_dict().items()}
@HOOKS.register_module(force=True)
class Mi300aNativeAudit(Hook):
 def before_run(self,runner):
  core=runner.model.module;assert all(v.device.type=='cuda' for v in core.parameters())
  assert runner.model.gradient_accumulation_steps()==1
  audit.update(trainable_parameters=sum(v.numel() for v in core.parameters() if v.requires_grad),parameter_dtypes=sorted({str(v.dtype) for v in core.parameters()}),active_attention_dropouts=sorted({float(v.dropout_p) for v in core.modules() if v.__class__.__name__=='FlashAttention'}))
  holder['gradient_names']=set()
  for name,v in core.named_parameters():
   if v.requires_grad:
    def check_grad(g,name=name):
     assert g.device.type=='cuda' and torch.isfinite(g).all(),name
     holder['gradient_names'].add(name);return g
    v.register_hook(check_grad)
 def before_train_iter(self,runner):
  holder['gradient_names'].clear();holder['probes']=[(v,v.detach().flatten()[:64].clone()) for v in runner.model.module.parameters() if v.requires_grad]
 def after_train_iter(self,runner):
  core=runner.model.module;loss=runner.outputs['loss'];assert loss.device.type=='cuda' and torch.isfinite(loss)
  assert holder['gradient_names'] and all(torch.isfinite(v).all() for v in core.parameters())
  changed=sum(not torch.equal(v.detach().flatten()[:64],before) for v,before in holder.pop('probes'));assert changed>0
  opt=runner.model.optimizer.optimizer
  assert all(p.device.type=='cuda' for group in opt.param_groups for p in group['params'])
  assert all(v.device.type=='cuda' for state in opt.state.values() for k,v in state.items() if isinstance(v,torch.Tensor) and k!='step')
  assert runner.model.global_steps==runner.iter+1
  audit['updates'].append(dict(finite_gpu_gradient_tensors=len(holder['gradient_names']),changed_parameter_probes=changed,finite_gpu_weights=True,learning_rates=[float(g['lr']) for g in opt.param_groups],optimizer_device='GPU'))
  audit['native_losses'].append({k:float(v) for k,v in runner.outputs.get('log_vars',{}).items()});print('NATIVE_GPU_OPTIMIZER_UPDATE',runner.model.global_steps,flush=True)
 def after_run(self,runner):
  assert len(audit['updates'])==3 and runner.model.global_steps==3
  core=runner.model.module;expected=hashes(core);saved=trained/'final.pth';save_checkpoint(core,str(saved),optimizer=None,meta=dict(smoke_steps=3))
  state=torch.load(saved,map_location='cpu',weights_only=False,mmap=True)['state_dict']
  # The pinned MMCV saver deliberately serializes nonpersistent buffers as well.
  # Load only canonical state, after proving that every extra key is declared nonpersistent.
  nonpersistent={prefix+'.'+name if prefix else name for prefix,module in core.named_modules() for name in module._non_persistent_buffers_set}
  extra=set(state)-set(expected);assert not (set(expected)-set(state)) and extra.issubset(nonpersistent),(sorted(set(expected)-set(state)),sorted(extra-nonpersistent))
  audit['native_checkpoint_nonpersistent_extras']=sorted(extra)
  state={k:v for k,v in state.items() if k in expected};assert set(state)==set(expected)
  for key,value in state.items():assert dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())==expected[key]
  name,param=next((n,v) for n,v in core.named_parameters() if v.requires_grad)
  with torch.no_grad():param.flatten()[0].add_(1)
  info=core.load_state_dict(state,strict=True);assert not info.missing_keys and not info.unexpected_keys;assert hashes(core)==expected;del state
  core.eval();infer=json.loads((r/'artifacts/unidrive-prepared-input.json').read_text());raw=torch.load(d/infer['input_relative'],map_location='cpu',weights_only=False)
  def unpack(x):
   if isinstance(x,DataContainer):return unpack(x.data[0])
   if isinstance(x,torch.Tensor):return x.cpu().numpy()
   if isinstance(x,dict):return {k:unpack(v) for k,v in x.items()}
   if isinstance(x,(tuple,list)):return [unpack(v) for v in x]
   return x
  payload=unpack(raw)
  for k in list(payload):
   if k.startswith('gt_') and k!='gt_ego_fut_cmd':del payload[k]
  assert 'gt_ego_fut_trajs' not in payload and 'gt_ego_fut_masks' not in payload
  def gpu(x):
   if isinstance(x,np.ndarray):return torch.from_numpy(x.copy()).to('cuda')
   if isinstance(x,dict):return {k:gpu(v) for k,v in x.items()}
   if isinstance(x,list):return [gpu(v) for v in x]
   return x
  inputs={k:(copy.deepcopy(v) if k=='img_metas' else gpu(v)) for k,v in payload.items()}
  for module in core.modules():
   if module.__class__.__name__ in ['InstanceBank','EgoInstanceBank'] and hasattr(module,'reset'):module.reset()
  torch.manual_seed(42)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out=core.planning_head.forward_test(**inputs)
  trajectory=out['traj'];assert trajectory.device.type=='cuda' and tuple(trajectory.shape)==(1,6,2) and torch.isfinite(trajectory).all()
  audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip,flash_attn=flash_attn.__version__,triton=triton.__version__,effective_config=cfg.to_dict(),reload=dict(mode='Native MMCV full unmerged weights into same model after explicit parameter perturbation',matching_state_tensors=len(expected),exact_hashes=True,trajectory_shape=list(trajectory.shape),finite=True,sample_token=infer['sample_token'],future_targets_excluded=True))
  (a.output/'result.json').write_text(json.dumps(audit,indent=2,default=str)+chr(10));print('SMOKE_PASS',flush=True)
original_register=BaseRunner.register_hook
def bounded_register(self,hook,*args,**kwargs):
 if hook.__class__.__name__=='LoRAMergeHook':audit['lora_export_merge']='Skipped optional after-run export; preserve exact unmerged adapter checkpoint';return
 return original_register(self,hook,*args,**kwargs)
BaseRunner.register_hook=bounded_register
cfg.custom_hooks=list(cfg.get('custom_hooks') or [])+[dict(type='Mi300aNativeAudit',priority='LOW')]
custom_train_model(model,[dataset],cfg,distributed=True,validate=False,timestamp='instinct-three-updates',meta=dict(seed=42))
torch.distributed.destroy_process_group()
