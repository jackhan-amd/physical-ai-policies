"""Reconstructed OpenDriveVLA supervised fine-tuning; not an official launcher."""
import argparse,copy,hashlib,json,os,random,re,time
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root','output']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();r,m,d=a.work_root,a.models_root,a.data_root;a.output.mkdir(parents=True,exist_ok=True)
import numpy as np
import torch,torch.distributed as dist
from transformers import AutoTokenizer
from llava.model.language_model.llava_qwen import LlavaQwenConfig,LlavaQwenForCausalLM
np.int=int;np.float=float;np.bool=bool
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.cuda.set_device(0);torch.backends.cuda.preferred_blas_library('cublas');random.seed(42);np.random.seed(42);torch.manual_seed(42)
dist.init_process_group('nccl');assert dist.get_world_size()==1
receipt=json.loads((r/'artifacts/opendrive-training-input.json').read_text());os.chdir(receipt['fixture_working_directory'])
ptr=json.loads((r/'artifacts/opendrivevla-checkpoint.json').read_text());checkpoint=m/ptr['checkpoint_relative']
cfg=LlavaQwenConfig.from_pretrained(checkpoint);cfg.image_aspect_ratio='pad';cfg.vision_tower_test_mode=True;cfg.use_cache=False
print('LOAD_RELEASED_COMPLETE_MODEL',flush=True)
model,info=LlavaQwenForCausalLM.from_pretrained(checkpoint,config=cfg,torch_dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',output_loading_info=True,low_cpu_mem_usage=True)
assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=False,local_files_only=True)
assert len(tokenizer)==model.get_input_embeddings().weight.shape[0]
tower=model.get_vision_tower();native=tower.vision_tower.vision_model
# Explicit reconstruction: frozen learned perception, full language/projector updates.
model.requires_grad_(True);tower.requires_grad_(False)
# Generic image unpadding is not used by the UniAD-feature branch. Preserve its
# checkpoint bytes, including nonfinite values, without optimizing this dormant parameter.
model.get_model().image_newline.requires_grad_(False)
for v in model.parameters():
 if v.requires_grad:v.data=v.data.float()
model.train();tower.eval();assert all(v.device.type=='cuda' for v in model.parameters())
trainable=[(n,v) for n,v in model.named_parameters() if v.requires_grad]
assert trainable and not any('vision_tower' in n for n,v in trainable)
assert all(torch.isfinite(v).all() for n,v in trainable)
dormant_nonfinite=[n for n,v in model.named_parameters() if not torch.isfinite(v).all()]
assert set(dormant_nonfinite).issubset({'model.image_newline'}),dormant_nonfinite
print('DORMANT_CHECKPOINT_NONFINITE',dormant_nonfinite,flush=True)
def tensor_hash(value):
 return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
dormant_initial_hash=tensor_hash(model.get_model().image_newline)
assert any('projector' in n for n,v in trainable) and any('layers.' in n for n,v in trainable)
optimizer=torch.optim.AdamW([v for n,v in trainable],lr=1e-5,betas=(0.9,0.999),eps=1e-8,weight_decay=0.0)
state_names=[n for n in ['prev_frame_info','test_track_instances','l2g_r_mat','l2g_t','scene_token','timestamp'] if hasattr(native,n)]
initial={n:copy.deepcopy(getattr(native,n)) for n in state_names}
calls=[];hook=tower.register_forward_hook(lambda *args:calls.append(True))
def reset():
 for n,v in initial.items():setattr(native,n,copy.deepcopy(v))
 if hasattr(native.track_base,'clear'):native.track_base.clear()
def gpu(x):
 if isinstance(x,torch.Tensor):return x.to('cuda')
 if isinstance(x,dict):return {k:(copy.deepcopy(v) if k=='img_metas' else gpu(v)) for k,v in x.items()}
 if isinstance(x,list):return [gpu(v) for v in x]
 return x
file=d/receipt['fixture_relative'];assert hashlib.sha256(file.read_bytes()).hexdigest()==receipt['fixture_sha256']
raw=torch.load(file,map_location='cpu',weights_only=False)
assert raw['labels'].ne(-100).sum()==receipt['supervised_tokens']
updates=[];torch.cuda.reset_peak_memory_stats()
for step in range(3):
 batch=gpu(copy.deepcopy(raw));reset();optimizer.zero_grad(set_to_none=True)
 probes={n:v.detach().clone() for n,v in trainable};count=len(calls)
 torch.cuda.synchronize();start=time.perf_counter()
 with torch.autocast('cuda',dtype=torch.bfloat16):out=model(**batch,use_cache=False);loss=out.loss
 assert model.get_model().image_newline.grad is None
 assert loss.device.type=='cuda' and torch.isfinite(loss),loss
 loss.backward();gradnames=[]
 for n,v in trainable:
  if v.grad is not None:
   assert v.grad.device.type=='cuda' and torch.isfinite(v.grad).all(),n
   if torch.count_nonzero(v.grad):gradnames.append(n)
 assert gradnames and any('projector' in n for n in gradnames),gradnames
 norm=torch.nn.utils.clip_grad_norm_([v for n,v in trainable],1.0);assert torch.isfinite(norm)
 optimizer.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start
 changed=[n for n,v in trainable if not torch.equal(probes[n],v.detach())]
 bad=[n for n,v in trainable if not torch.isfinite(v).all()]
 print('UPDATE_AUDIT',json.dumps(dict(changed=len(changed),nonfinite=bad,loss=float(loss),norm=float(norm),dtypes=sorted({str(v.dtype) for n,v in trainable}))),flush=True)
 assert changed and not bad,(changed,bad)
 assert all(v.device.type=='cuda' for s in optimizer.state.values() for k,v in s.items() if isinstance(v,torch.Tensor) and k!='step')
 assert len(calls)>count
 item=dict(step=step+1,loss=float(loss),gradient_norm=float(norm),nonzero_gpu_gradient_tensors=len(gradnames),changed_parameter_tensors=len(changed),vision_forward_calls=len(calls)-count,synchronized_update_s=elapsed)
 updates.append(item);print('GPU_OPTIMIZER_UPDATE',json.dumps(item),flush=True)
 del out,loss,batch,probes
optimizer.zero_grad(set_to_none=True)
assert tensor_hash(model.get_model().image_newline)==dormant_initial_hash
def hashes(module):
 return {n:tensor_hash(v) for n,v in module.state_dict().items()}
expected=hashes(model)
saved=m/'smoke-checkpoints/opendrivevla'/a.output.parent.name;saved.mkdir(parents=True,exist_ok=True)
model.config.save_pretrained(saved);tokenizer.save_pretrained(saved);torch.save(model.state_dict(),saved/'pytorch_model.bin')
state=torch.load(saved/'pytorch_model.bin',map_location='cpu',weights_only=False,mmap=True)
with torch.no_grad():trainable[0][1].flatten()[0].add_(1)
assert hashes(model)!=expected
loaded=model.load_state_dict(state,strict=True);assert not loaded.missing_keys and not loaded.unexpected_keys
assert hashes(model)==expected;del state,optimizer
print('STRICT_FULL_WEIGHTS_RELOAD_MATCH',len(expected),flush=True)
model.eval();reset();infer=json.loads((r/'artifacts/opendrive-prepared-input.json').read_text());obs=torch.load(d/infer['input_relative'],map_location='cpu',weights_only=False)
for k in list(obs['uniad_data']):
 if (k.startswith('gt_') and k not in ['gt_lane_labels','gt_lane_masks']) or k in ['sdc_planning','sdc_planning_mask']:del obs['uniad_data'][k]
obs['uniad_data']['sdc_planning']=[None];obs['uniad_data']['sdc_planning_mask']=[None];obs=gpu(obs)
count=len(calls);torch.manual_seed(42)
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):ids=model.generate(obs['input_ids'],uniad_data=obs['uniad_data'],uniad_pth=None,qa_instance_ind=None,do_sample=False,temperature=0,max_new_tokens=512,num_beams=1,use_cache=True)
answer=tokenizer.batch_decode(ids,skip_special_tokens=True)[0];print('RELOADED_NATIVE_GENERATION',repr(answer),flush=True)
number=r'[-+]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][-+]?[0-9]+)?'
pairs=re.findall(r'[\[(]\s*('+number+r')\s*,\s*('+number+r')\s*[\])]',answer)
# Match exactly six explicit coordinate pairs; never accept parser zero-padding.
coordinates=np.asarray(pairs,dtype=np.float32);assert coordinates.shape==(6,2) and np.isfinite(coordinates).all(),answer
assert len(calls)>count
from drivevla.utils.trajectory_utils import retrieve_traj,check_traj
parsed=retrieve_traj(answer);check_traj(parsed);assert np.allclose(parsed,coordinates,rtol=1e-5,atol=1e-5)
record=dict(status='SMOKE_PASS',model='opendrivevla',training_provenance='Reconstructed supervised launcher using native dataset, preprocessing and model cross-entropy; not the unreleased official training launcher',device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=ptr['revision'],source_commit='10e8095bc618d508cb70cca37b6956ac4db6e9f3',loading_info=info,updates=updates,trainable_parameters=sum(v.numel() for n,v in trainable),trainable_names=[n for n,v in trainable],dormant_checkpoint_nonfinite=dormant_nonfinite,dormant_image_newline_preserved=True,trainable_storage_dtype='float32',autocast_dtype='bfloat16',frozen_vision_dtype='bfloat16',optimizer=dict(name='torch.optim.AdamW',lr=1e-5,betas=[0.9,0.999],eps=1e-8,weight_decay=0.0,gradient_clip=1.0,schedule='constant',batch=1,accumulation=1,steps=3),input=receipt,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),reload=dict(mode='Strict full weights into same model after explicit parameter perturbation',matching_state_tensors=len(expected),exact_hashes=True,trajectory_shape=[1,6,2],trajectory=coordinates.tolist(),text=answer,vision_forward_calls=len(calls)-count,future_targets_excluded=True),effective_config=model.config.to_dict(),optimizer_resume_evaluated=False,quality_evaluation='NOT_RUN',throughput_benchmark='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2,default=str)+chr(10));print('SMOKE_PASS',flush=True)
dist.destroy_process_group()
