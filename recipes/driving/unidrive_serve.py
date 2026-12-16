"""Serve the native UniDriveVLA planning head on a recorded nuScenes input."""
import argparse,copy,faulthandler,hashlib,json,os,socket,subprocess,sys,time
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
 import torch,mmcv
 from mmcv.parallel import DataContainer
 from mmdet.models import build_detector
 import projects.mmdet3d_plugin
 from openpi.serving.websocket_policy_server import WebsocketPolicyServer
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 assert os.environ['FLASH_ATTENTION_TRITON_AMD_ENABLE']=='TRUE'
 torch.manual_seed(42);torch.backends.cuda.preferred_blas_library('cublas')
 cfg=mmcv.Config.fromfile(str(a.work_root/'artifacts/unidrive-input/checkpoint-config.py'))
 assets=json.loads((a.work_root/'artifacts/unidrive-constructor-assets.json').read_text())
 cfg.model.planning_head.pretrained_path=str(a.models_root/assets['vlm_relative'])
 cfg.model.planning_head.occworld_vae_path=str(a.models_root/assets['vae_relative'])
 assert hashlib.sha256((a.models_root/assets['vae_relative']).read_bytes()).hexdigest()==assets['vae_sha256']
 anchors=json.loads((a.work_root/'artifacts/unidrive-input/learned-anchor-assets.json').read_text())
 decoder=cfg.model.planning_head.unified_decoder_cfg
 for item in anchors:
  file=a.work_root/'artifacts/unidrive-input'/Path(item['constructor_asset']).name
  assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']
  if item['parameter'].endswith('det_instance_bank.anchor'):decoder.det_instance_bank.anchor=str(file)
  elif item['parameter'].endswith('map_instance_bank.anchor'):decoder.map_instance_bank.anchor=str(file)
  elif item['parameter'].endswith('motion_anchor'):decoder.motion_anchor=str(file)
 print('BUILDING_NATIVE_MODEL',flush=True)
 model=build_detector(cfg.model)
 pointer=json.loads((a.work_root/'artifacts/unidrivevla-checkpoint.json').read_text())
 checkpoint=a.models_root/pointer['checkpoint_relative']/'UniDriveVLA_Stage3_Nuscenes_2B.pt'
 state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)['module']
 result=model.load_state_dict(state,strict=True)
 assert not result.missing_keys and not result.unexpected_keys
 model=model.to('cuda').eval();assert all(x.device.type=='cuda' for x in model.parameters())
 print('STRICT_CHECKPOINT_ON_GPU',flush=True)
 receipt=json.loads((a.work_root/'artifacts/unidrive-prepared-input.json').read_text())
 file=a.data_root/receipt['input_relative'];assert hashlib.sha256(file.read_bytes()).hexdigest()==receipt['input_sha256']
 raw=torch.load(file,map_location='cpu',weights_only=False)
 def unpack(x):
  if isinstance(x,DataContainer):return unpack(x.data[0])
  if isinstance(x,torch.Tensor):return x.cpu().numpy()
  if isinstance(x,dict):return {k:unpack(v) for k,v in x.items()}
  if isinstance(x,(tuple,list)):return [unpack(v) for v in x]
  return x
 payload=unpack(raw)
 excluded=[k for k in payload if k.startswith('gt_') and k!='gt_ego_fut_cmd']
 for key in excluded:del payload[key]
 assert 'gt_ego_fut_trajs' not in payload and 'gt_ego_fut_masks' not in payload
 (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
 def tensors(x):
  if isinstance(x,torch.Tensor):yield x
  elif isinstance(x,dict):
   for v in x.values():yield from tensors(v)
  elif isinstance(x,(list,tuple)):
   for v in x:yield from tensors(v)
  elif hasattr(x,'tensor'):yield x.tensor
 class Policy:
  def infer(self,obs):
   def gpu(x):
    if isinstance(x,np.ndarray):return torch.from_numpy(x.copy()).to('cuda')
    if isinstance(x,dict):return {k:gpu(v) for k,v in x.items()}
    if isinstance(x,list):return [gpu(v) for v in x]
    return x
   inputs={k:(copy.deepcopy(v) if k=='img_metas' else gpu(v)) for k,v in obs.items()}
   for module in model.modules():
    if module.__class__.__name__ in ['InstanceBank','EgoInstanceBank'] and hasattr(module,'reset'):module.reset()
   torch.manual_seed(42)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    output=model.planning_head.forward_test(**inputs)
   torch.cuda.synchronize();traj=output['traj']
   assert traj.device.type=='cuda' and tuple(traj.shape)==(1,6,2) and torch.isfinite(traj).all()
   values=list(tensors(output));assert values
   assert all(torch.isfinite(x).all() for x in values if x.is_floating_point())
   return dict(trajectory=traj.float().cpu().numpy(),finite_native_output_tensors=len(values))
 ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=pointer['revision'],source_commit='9ab5308c8146cd1124d11cbc315144852b56b5bb',strict_full_checkpoint=True,parameter_dtypes=sorted({str(x.dtype) for x in model.parameters()}),autocast='bfloat16',attention_backend='Official FlashAttention Triton AMD; eval dropout zero',training_attention_validated=False,seed=42,num_sample_steps=model.planning_head.num_sample_steps,model_config=cfg.model.to_dict(),constructor_assets=assets,sample_token=receipt['sample_token'],scene=receipt['scene'],input_sha256=receipt['input_sha256'],input_shapes=receipt['fixture_contents'],excluded_future_target_keys=excluded,route_command='Native annotated maneuver condition; future positions and masks excluded',temporal_cache='Native instance banks reset before each request',preprocessing='Publisher native test pipeline outside request timing')
 ready=json.loads(json.dumps(ready,default=str));(a.output/'server-ready.json').write_text(json.dumps(ready,indent=2))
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
record=dict(status='SERVING_SMOKE_PASS',model='unidrivevla',transport='WebSocket adapter',handler='Native QwenVL3APlanningHead.forward_test',publisher_native_model_server=False,requests=3,response_shape=[1,6,2],responses_finite=True,model_loaded_once=True,runtime=ready,diagnostic_client_latency_s=latencies,server_stopped=True,throughput_benchmark='NOT_RUN',driving_quality_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)
