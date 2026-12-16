"""Serve the complete released OpenDriveVLA through the native generation API."""
import argparse,copy,faulthandler,hashlib,json,os,re,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['work-root','models-root','data-root','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--server',action='store_true');p.add_argument('--port',type=int)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(a.work_root/'sources/openpi/src'),str(a.work_root/'sources/openpi/packages/openpi-client/src')]
import numpy as np
from openpi_client import msgpack_numpy
faulthandler.enable();faulthandler.dump_traceback_later(240,repeat=True)
if a.server:
 import torch,torch.distributed as dist,deepspeed
 from transformers import AutoTokenizer
 from llava.model.language_model.llava_qwen import LlavaQwenConfig,LlavaQwenForCausalLM
 from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN,DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN
 from drivevla.utils.trajectory_utils import retrieve_traj,check_traj
 from openpi.serving.websocket_policy_server import WebsocketPolicyServer
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.manual_seed(42);torch.cuda.set_device(0);torch.backends.cuda.preferred_blas_library('cublas')
 np.int=int;np.float=float;np.bool=bool
 receipt=json.loads((a.work_root/'artifacts/opendrive-prepared-input.json').read_text())
 cwd=Path(receipt['fixture_working_directory']);assert cwd.is_relative_to(a.data_root)
 projects=cwd/'projects';expected=a.work_root/'sources/opendrivevla/projects'
 if not projects.exists():projects.symlink_to(expected,target_is_directory=True)
 assert projects.resolve()==expected.resolve()
 os.chdir(cwd)
 asset=json.loads((a.work_root/'artifacts/opendrivevla-checkpoint.json').read_text());checkpoint=a.models_root/asset['checkpoint_relative']
 cfg=LlavaQwenConfig.from_pretrained(str(checkpoint));cfg.image_aspect_ratio='pad';cfg.vision_tower_test_mode=True
 print('LOADING_COMPLETE_NATIVE_CHECKPOINT',flush=True)
 model,info=LlavaQwenForCausalLM.from_pretrained(str(checkpoint),config=cfg,torch_dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',output_loading_info=True,low_cpu_mem_usage=True)
 assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
 tokenizer=AutoTokenizer.from_pretrained(str(checkpoint),use_fast=True)
 added=0
 if getattr(cfg,'mm_use_im_patch_token',True):added+=tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN],special_tokens=True)
 if getattr(cfg,'mm_use_im_start_end',False):added+=tokenizer.add_tokens([DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN],special_tokens=True)
 assert added==0 and model.get_input_embeddings().weight.shape[0]==len(tokenizer),'Token inventory differs from released trained embedding'
 model=model.eval();assert all(x.device.type=='cuda' for x in model.parameters())
 tower=model.get_vision_tower();assert tower.is_loaded
 native=tower.vision_tower.vision_model
 state_names=[name for name in ['prev_frame_info','test_track_instances','l2g_r_mat','l2g_t','scene_token','timestamp'] if hasattr(native,name)]
 initial={k:copy.deepcopy(getattr(native,k)) for k in state_names}
 calls=[]
 def vision_hook(module,inputs,output):calls.append(True)
 hook=tower.register_forward_hook(vision_hook)
 os.environ['LOCAL_RANK']='0'
 store=Path(os.environ['LOCAL_RUNTIME_ROOT'])/'torch-group'
 dist.init_process_group('nccl',init_method='file://'+str(store),rank=0,world_size=1)
 ds_config=dict(fp16={'enabled':False},bf16={'enabled':True},zero_optimization={'stage':0},train_micro_batch_size_per_gpu=1,wall_clock_breakdown=False,inference_mode=True)
 engine,_,_,_=deepspeed.initialize(model=model,config=ds_config,model_parameters=[],dist_init_required=False)
 engine.eval();assert all(x.device.type=='cuda' for x in engine.module.parameters())
 file=a.data_root/receipt['input_relative'];assert hashlib.sha256(file.read_bytes()).hexdigest()==receipt['input_sha256']
 raw=torch.load(file,map_location='cpu',weights_only=False)
 removed=[]
 for key in list(raw['uniad_data']):
  if (key.startswith('gt_') and key not in ['gt_lane_labels','gt_lane_masks']) or key in ['sdc_planning','sdc_planning_mask']:
   removed.append(key);del raw['uniad_data'][key]
 # Native eval wrapper indexes these annotation slots even when no target is supplied.
 # Keep only the absent-value batch structure, never the future target tensors.
 raw['uniad_data']['sdc_planning']=[None]
 raw['uniad_data']['sdc_planning_mask']=[None]
 def pack(x):
  if isinstance(x,torch.Tensor):return x.cpu().numpy()
  if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
  if isinstance(x,(list,tuple)):return [pack(v) for v in x]
  return x
 payload=pack(dict(input_ids=raw['input_ids'],uniad_data=raw['uniad_data']))
 (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
 number=r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
 pair=re.compile(r'[\[(]\s*('+number+r')\s*,\s*('+number+r')\s*[\])]')
 class Policy:
  def infer(self,obs):
   def gpu(x):
    if isinstance(x,np.ndarray):return torch.from_numpy(x.copy()).to('cuda')
    if isinstance(x,dict):return {k:(copy.deepcopy(v) if k=='img_metas' else gpu(v)) for k,v in x.items()}
    if isinstance(x,list):return [gpu(v) for v in x]
    return x
   inputs=gpu(copy.deepcopy(obs))
   for key,value in initial.items():setattr(native,key,copy.deepcopy(value))
   if hasattr(native.track_base,'clear'):native.track_base.clear()
   count=len(calls);torch.manual_seed(42)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    ids=engine.generate(inputs['input_ids'],uniad_data=inputs['uniad_data'],uniad_pth=None,qa_instance_ind=None,do_sample=False,temperature=0,max_new_tokens=512,num_beams=1)
   torch.cuda.synchronize();assert ids.device.type=='cuda' and ids.numel()>0 and len(calls)>count
   answer=tokenizer.batch_decode(ids,skip_special_tokens=True)[0]
   actual=pair.findall(answer);assert len(actual)==6,repr(answer)
   coordinates=np.asarray(actual,dtype=np.float32);assert coordinates.shape==(6,2) and np.isfinite(coordinates).all()
   parsed=retrieve_traj(answer);check_traj(parsed);assert np.allclose(parsed,coordinates,rtol=1e-5,atol=1e-5)
   return dict(trajectory=coordinates[None],text=answer,output_token_count=int(ids.shape[-1]),vision_forward_calls=len(calls)-count,raw_coordinate_pairs=len(actual))
 ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=asset['revision'],source_commit='10e8095bc618d508cb70cca37b6956ac4db6e9f3',loading_info=info,vision_weights_loaded=True,vision_feature_cache_bypass=False,attention_backend='sdpa',dtype='bfloat16',seed=42,sampling=dict(do_sample=False,temperature=0,max_new_tokens=512,num_beams=1),deepspeed=ds_config,model_config=model.config.to_dict(),sample_token=receipt['sample_token'],scene=receipt['scene'],input_sha256=receipt['input_sha256'],question=receipt['question'],input_shapes=receipt['shape'],withheld_target_tensors=removed,absent_annotation_slots={'sdc_planning':'[None]','sdc_planning_mask':'[None]'},retained_map_annotations='Native map IoU diagnostic requires gt_lane_labels and gt_lane_masks; future trajectory targets excluded',temporal_state_reset=state_names,preprocessing='Publisher dataset and collator outside request timing; vision and text generation inside')
 ready=json.loads(json.dumps(ready,default=str));(a.output/'server-ready.json').write_text(json.dumps(ready,indent=2))
 print('FULL_NATIVE_MODEL_ON_GPU',flush=True)
 WebsocketPolicyServer(Policy(),host='127.0.0.1',port=a.port,metadata=ready).serve_forever();raise SystemExit
from websockets.sync.client import connect
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
cmd=[sys.executable,__file__,'--server','--port',str(port)]
for key in ['work-root','models-root','data-root','output']:cmd+=['--'+key,str(getattr(a,key.replace('-','_')))]
latencies=[]
with (a.output/'server.log').open('w') as log:
 process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 try:
  deadline=time.monotonic()+1000
  while time.monotonic()<deadline:
   assert process.poll() is None,'Server exited; inspect server.log'
   try:client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,ping_interval=None,ping_timeout=None);break
   except OSError:time.sleep(1)
  else:raise TimeoutError('Server readiness timeout')
  with client:
   ready=msgpack_numpy.unpackb(client.recv(timeout=30));payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
   for index in range(3):
    start=time.perf_counter();client.send(msgpack_numpy.packb(payload));wire=client.recv(timeout=360)
    if isinstance(wire,str):raise RuntimeError(wire)
    response=msgpack_numpy.unpackb(wire)
    traj=np.asarray(response['trajectory']);assert traj.shape==(1,6,2) and np.isfinite(traj).all()
    latencies.append(time.perf_counter()-start);print('RESPONSE_FINITE',index+1,flush=True)
 finally:
  if process.poll() is None:process.terminate()
  try:process.wait(timeout=30)
  except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model='opendrivevla',transport='WebSocket adapter',handler='Native LlavaQwenForCausalLM.generate with DeepSpeed Zero-0',publisher_native_model_server=False,requests=3,response_shape=[1,6,2],responses_finite=True,model_loaded_once=True,runtime=ready,diagnostic_client_latency_s=latencies,server_stopped=True,throughput_benchmark='NOT_RUN',driving_quality_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)
