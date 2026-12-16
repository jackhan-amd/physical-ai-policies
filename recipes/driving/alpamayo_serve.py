"""Serve released Alpamayo models through a loopback OpenPI transport adapter."""
import argparse,copy,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--model',choices=['alpamayo2-edge','alpamayo-1.5','alpamayo-2-super'],required=True)
p.add_argument('--server',action='store_true');p.add_argument('--port',type=int)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(a.work_root/'sources/openpi/src'),str(a.work_root/'sources/openpi/packages/openpi-client/src')]
import numpy as np
from openpi_client import msgpack_numpy
if a.server:
 import torch
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42)
 edge=a.model=='alpamayo2-edge';super_model=a.model=='alpamayo-2-super'
 if edge:
  from alpamayo2_edge.checkpoint import load_model
  from alpamayo2_edge import helper
  from alpamayo2_edge.inference import predict
  asset=next(x for x in json.loads((a.work_root/'artifacts/checkpoints.json').read_text()) if x['model']=='nvidia/Alpamayo2-Edge')
  model,loading=load_model(str(a.models_root/asset['checkpoint_relative']),device='cuda',dtype='bfloat16',attn_implementation='sdpa',local_files_only=True)
  prepared_root=a.data_root/'prepared/alpamayo2-edge';receipt=json.loads((prepared_root/'input.json').read_text());input_file=prepared_root/receipt['file']
 else:
  asset=json.loads((a.work_root/f'artifacts/{a.model}-checkpoint.json').read_text())
  if super_model:
   from alpamayo2_super import helper
   from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super as Model
  else:
   from alpamayo1_5 import helper
   from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5 as Model
  model,loading=Model.from_pretrained(str(a.models_root/asset['checkpoint_relative']),dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True,local_files_only=True)
  model=model.to('cuda').eval()
  receipt=json.loads((a.work_root/f'artifacts/{a.model}-input.json').read_text());input_file=a.data_root/receipt['input_relative']
 assert not any(loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),loading
 assert all(x.device.type=='cuda' for x in model.parameters())
 assert hashlib.sha256(input_file.read_bytes()).hexdigest()==receipt['sha256']
 raw=torch.load(input_file,map_location='cpu',weights_only=False) # Our own checksum-verified cached observations.
 if not edge and not super_model:
  messages=helper.create_message(frames=raw['image_frames'].flatten(0,1),camera_indices=raw['camera_indices'])
  processor=helper.get_processor(model.tokenizer)
  tokens=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,continue_final_message=True,return_dict=True,return_tensors='pt')
  prepared=dict(tokenized_data=tokens,ego_history_xyz=raw['ego_history_xyz'],ego_history_rot=raw['ego_history_rot'])
 else:prepared=helper.prepare_model_inputs(raw,model.config,model.tokenizer)
 prepared['tokenized_data']=dict(prepared['tokenized_data'])
 def to_numpy(x):
  if isinstance(x,torch.Tensor):return x.detach().cpu().numpy()
  if isinstance(x,dict):return {k:to_numpy(v) for k,v in x.items()}
  if isinstance(x,(list,tuple)):return [to_numpy(v) for v in x]
  return x
 payload=to_numpy(prepared);(a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
 settings=dict(seed=42,top_p=0.98,top_k=None,temperature=0.6,num_traj_sets=1,num_traj_samples=1,max_generation_length=256,diffusion_kwargs={'inference_step':10})
 class Policy:
  def infer(self,observation):
   def tensor(x):
    if isinstance(x,np.ndarray):return torch.from_numpy(x.copy()).to('cuda')
    if isinstance(x,dict):return {k:tensor(v) for k,v in x.items()}
    if isinstance(x,list):return [tensor(v) for v in x]
    return x
   inputs=tensor(observation);torch.manual_seed(42)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    if edge:xyz,rot,extra=predict(model,inputs,settings,'cuda')
    elif super_model:xyz,rot,_,extra=model.sample_trajectories_from_data(data=inputs,top_p=0.98,top_k=None,temperature=0.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs={'inference_step':10},return_extra=True)
    else:xyz,rot,extra=model.sample_trajectories_from_data_with_vlm_rollout(data=inputs,top_p=0.98,top_k=None,temperature=0.6,num_traj_samples=1,num_traj_sets=1,max_generation_length=256,diffusion_kwargs={'inference_step':10},return_extra=True)
   torch.cuda.synchronize();assert xyz.device.type=='cuda' and torch.isfinite(xyz).all() and torch.isfinite(rot).all()
   assert xyz.shape[-2:]==(64,3) and rot.shape[-3:]==(64,3,3)
   return dict(pred_xyz=xyz.float().cpu().numpy(),pred_rot=rot.float().cpu().numpy())
 ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=asset['revision'],input_sha256=receipt['sha256'],input_type='Recorded PhysicalAI-AV publisher example',synthetic_input=False,parameters=settings,attention_backend='sdpa',dtype='bfloat16',loading_info=loading,model_config=model.config.to_dict(),input_shapes={k:list(v.shape) for k,v in raw.items() if isinstance(v,torch.Tensor)},preprocessing='Publisher processor outside request timing; prepared tensors cross WebSocket')
 ready=json.loads(json.dumps(ready,default=lambda x:sorted(x) if isinstance(x,set) else str(x)))
 (a.output/'server-ready.json').write_text(json.dumps(ready,indent=2,default=str))
 from openpi.serving.websocket_policy_server import WebsocketPolicyServer
 WebsocketPolicyServer(Policy(),host='127.0.0.1',port=a.port,metadata=ready).serve_forever()
 raise SystemExit
from websockets.sync.client import connect
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
cmd=[sys.executable,__file__,'--server','--port',str(port),'--model',a.model]
for name in ['work-root','models-root','data-root','output']:cmd+=['--'+name,str(getattr(a,name.replace('-','_')))]
latencies=[];shapes=[]
with (a.output/'server.log').open('w') as log:
 process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 try:
  deadline=time.monotonic()+900
  while time.monotonic()<deadline:
   assert process.poll() is None,'Server exited; inspect server.log'
   try:client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,ping_interval=None,ping_timeout=None);break
   except OSError:time.sleep(1)
  else:raise TimeoutError('Server readiness timeout')
  with client:
   ready=msgpack_numpy.unpackb(client.recv(timeout=30));payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
   for _ in range(3):
    start=time.perf_counter();client.send(msgpack_numpy.packb(payload));response=msgpack_numpy.unpackb(client.recv(timeout=300))
    xyz=np.asarray(response['pred_xyz']);rot=np.asarray(response['pred_rot'])
    assert xyz.shape[-2:]==(64,3) and rot.shape[-3:]==(64,3,3) and np.isfinite(xyz).all() and np.isfinite(rot).all()
    latencies.append(time.perf_counter()-start);shapes.append(dict(pred_xyz=list(xyz.shape),pred_rot=list(rot.shape)))
 finally:
  if process.poll() is None:process.terminate()
  try:process.wait(timeout=30)
  except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model=a.model,transport='WebSocket',handler='OpenPI transport around publisher trajectory sampler',publisher_native_model_server=False,requests=3,model_loaded_once=True,responses_finite=True,response_shapes=shapes,runtime=ready,diagnostic_client_latency_s=latencies,server_stopped=True,throughput_benchmark='NOT_RUN',driving_quality_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2,default=str));print(json.dumps(record,indent=2,default=str),flush=True)
