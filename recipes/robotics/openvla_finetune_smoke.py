"""Bound the publisher LoRA loop to three real LIBERO optimizer updates."""
import argparse,functools,hashlib,importlib.util,inspect,json,math,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
assert not tf.config.get_visible_devices('GPU')
import numpy as np,torch
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.manual_seed(42);np.random.seed(42);tf.random.set_seed(42)
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(300,repeat=True)
source=a.work_root/'sources/openvla'
spec=importlib.util.spec_from_file_location('publisher_openvla_finetune',source/'vla-scripts/finetune.py')
native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
checkpoint=json.loads((a.work_root/'artifacts/openvla-checkpoint.json').read_text())
data=json.loads((a.work_root/'artifacts/openvla-finetune-assets.json').read_text())
base=a.models_root/checkpoint['checkpoint_relative']
trained=a.models_root/'smoke-checkpoints/openvla'/a.output.parent.name
cfg=native.FinetuneConfig(vla_path=str(base),data_root_dir=a.data_root/data['data_root_relative'],dataset_name=data['dataset_name'],run_root_dir=trained/'native',adapter_tmp_dir=trained/'adapters',batch_size=1,max_steps=2,save_steps=2,learning_rate=5e-4,grad_accumulation_steps=1,image_aug=False,shuffle_buffer_size=32,use_lora=True,lora_rank=32,lora_dropout=0.0,use_quantization=False,wandb_project='openvla-smoke',wandb_entity=None,run_id_note='instinct-libero-three-updates')
audit=dict(losses=[],updates=[],checkpoint_loads=[],seed=42,actual_optimizer_updates=3,native_max_steps=2,native_loop_indexing='zero-based; stops after indices 0, 1, 2')
holder={}
original_from=native.AutoModelForVision2Seq.from_pretrained
def checked_from(*args,**kwargs):
 kwargs['output_loading_info']=True
 model,info=original_from(*args,**kwargs)
 assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
 audit['checkpoint_loads'].append(dict(path=str(args[0]),all_keys_match=True))
 return model
native.AutoModelForVision2Seq.from_pretrained=checked_from
original_ddp=native.DDP
def checked_ddp(model,*args,**kwargs):
 holder['model']=model
 assert all(v.device.type=='cuda' for v in model.parameters())
 audit.update(trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),parameter_dtypes=sorted({str(v.dtype) for v in model.parameters()}))
 def forward_hook(module,inputs,kwargs,output):
  if output.loss is not None:
   assert output.loss.device.type=='cuda' and torch.isfinite(output.loss)
   audit['losses'].append(float(output.loss.detach()))
   print('NATIVE_GPU_LOSS',audit['losses'][-1],flush=True)
 model.register_forward_hook(forward_hook,with_kwargs=True)
 return original_ddp(model,*args,**kwargs)
native.DDP=checked_ddp
original_step=torch.optim.AdamW.step
def checked_step(optimizer,*args,**kwargs):
 params=[v for g in optimizer.param_groups for v in g['params'] if v.grad is not None]
 assert params and all(v.device.type=='cuda' and v.grad.device.type=='cuda' and torch.isfinite(v.grad).all() for v in params)
 before=[v.detach().clone() for v in params]
 out=original_step(optimizer,*args,**kwargs)
 assert all(torch.isfinite(v).all() for v in params)
 changed=sum(not torch.equal(x,v) for x,v in zip(before,params));assert changed>0
 audit['updates'].append(dict(finite_gpu_gradients=len(params),changed_parameter_tensors=changed,finite_gpu_weights=True))
 print('GPU_OPTIMIZER_UPDATE',len(audit['updates']),flush=True)
 return out
torch.optim.AdamW.step=checked_step
original_transform=native.RLDSBatchTransform.__call__
def checked_transform(transform,batch):
 if 'inference_input' not in holder:
  from PIL import Image
  holder['inference_input']=(Image.fromarray(batch['observation']['image_primary'][0]),batch['task']['language_instruction'].decode().lower())
  audit['first_observation']=dict(image_shape=list(batch['observation']['image_primary'][0].shape),image_sha256=hashlib.sha256(batch['observation']['image_primary'][0].tobytes()).hexdigest(),language=holder['inference_input'][1],dataset_name=str(batch['dataset_name']),action_shape=list(batch['action'].shape))
 return original_transform(transform,batch)
native.RLDSBatchTransform.__call__=checked_transform
inspect.unwrap(native.finetune)(cfg)
assert len(audit['updates'])==3 and len(audit['losses'])==3
adapters=list((trained/'adapters').glob('*/adapter_config.json'));assert len(adapters)==1
adapter=adapters[0].parent
from peft import PeftModel
base_model=original_from(str(base),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=True)
reloaded=PeftModel.from_pretrained(base_model,adapter).to('cuda').eval()
from peft import get_peft_model_state_dict
expected=get_peft_model_state_dict(holder['model']);actual=get_peft_model_state_dict(reloaded)
assert expected.keys()==actual.keys()
for key in expected:assert torch.equal(expected[key].detach().cpu().to(actual[key].dtype),actual[key].detach().cpu()),key
stats_files=list((trained/'native').glob('*/dataset_statistics.json'));assert len(stats_files)==1
reloaded.base_model.model.norm_stats=json.loads(stats_files[0].read_text())
processor=native.AutoProcessor.from_pretrained(str(base),trust_remote_code=True)
image,task=holder['inference_input']
inputs=processor('In: What action should the robot take to '+task+'?'+chr(10)+'Out:',image).to('cuda',dtype=torch.bfloat16)
with torch.inference_mode():actions=reloaded.predict_action(**inputs,unnorm_key=data['dataset_name'],do_sample=False)
assert actions.shape==(7,) and np.isfinite(actions).all()
from dataclasses import asdict
audit.update(status='SMOKE_PASS',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,tensorflow=tf.__version__,tensorflow_gpu_devices=0,config={k:str(v) if isinstance(v,Path) else v for k,v in asdict(cfg).items()},data_revision=data['revision'],reload=dict(mode='fresh base plus native PEFT saved adapter',matching_tensors=len(expected),finite_action_shape=list(actions.shape),input='First real RLDS observation and recorded task only',adapter=str(adapter)))
(a.output/'result.json').write_text(json.dumps(audit,indent=2)+chr(10))
print('SMOKE_PASS',flush=True)
if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
