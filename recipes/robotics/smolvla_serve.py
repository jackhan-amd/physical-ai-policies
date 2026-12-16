"""Bounded native LeRobot Zenoh serving with recorded PickPlace observations."""
import argparse,dataclasses,hashlib,importlib.metadata,inspect,json,os,socket,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
import numpy as np

DATA_REV='728583b5eaf9e739a7f119e2def466fa1d552402'
SOURCE='aa0428e97b1cb2e31e4a5215d93f6972fab59cee'
SEMANTICS='recorded-svla-so100-pickplace-native-v1'

def main():
 p=argparse.ArgumentParser()
 for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--server',action='store_true');p.add_argument('--port',type=int,default=0)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 assert subprocess.check_output(['git','-C',str(a.work_root/'sources/lerobot'),'rev-parse','HEAD'],text=True).strip()==SOURCE
 assets={r['model']:r for r in json.loads((a.work_root/'artifacts/checkpoints.json').read_text())}
 checkpoint=a.models_root/assets['lerobot/smolvla_base']['checkpoint_relative']
 backbone=a.models_root/assets['HuggingFaceTB/SmolVLM2-500M-Video-Instruct']['checkpoint_relative']
 dataset_root=a.data_root/'lerobot/svla_so100_pickplace'/DATA_REV
 info=json.loads((dataset_root/'meta/info.json').read_text())
 from lerobot.inference import FeatureSpec,RemoteInferenceConfig,ObservationSnapshot,ChunkRequest,ExecutionMode
 from lerobot.remote_inference.configs import ServerConfig,ModelConfig,ExecutionConfig,LanguageConfig
 from lerobot.transport import ZenohConfig
 names=tuple(info['features']['observation.state']['names'])
 assert len(names)==6 and info['fps']==30 and info['robot_type']=='so100'
 features=[FeatureSpec('observation.state',(6,),'float32',names=names,semantics=SEMANTICS)]
 for native,canonical in [('top','camera1'),('wrist','camera2')]:
  shape=tuple(info['features']['observation.images.'+native]['shape'])
  features.append(FeatureSpec('observation.images.'+canonical,shape,'uint8',kind='rgb',semantics='rgb-recorded-'+native+'-v1'))
 action=FeatureSpec('action',(6,),'float32',names=names,semantics=SEMANTICS)
 if not a.port:
  with socket.socket() as probe:probe.bind(('127.0.0.1',0));a.port=probe.getsockname()[1]
 endpoint=f'tcp/127.0.0.1:{a.port}'
 cfg=ServerConfig(deployment='smolvla-smoke',model=ModelConfig(repo_or_path=str(checkpoint),revision=assets['lerobot/smolvla_base']['revision'],device='cuda',tf32=False),execution=ExecutionConfig(supported_modes=['chunk'],action_fps=30.,action_deadline_s=180.,idle_timeout_s=300.,warmup_calls=2),language=LanguageConfig(enabled=False),zenoh=ZenohConfig(mode='peer',listen_endpoints=[endpoint]),semantics=SEMANTICS,robot_type='so100',features=features,action_feature=action)
 if a.server:
  import torch
  from lerobot.remote_inference import deployment
  from lerobot.policies.smolvla import SmolVLAPolicy
  from lerobot.scripts import lerobot_policy_server as server
  assert torch.version.hip and torch.cuda.device_count()==1
  props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
  torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42);np.random.seed(42)
  original_config=deployment.PreTrainedConfig.from_pretrained
  def local_config(*args,**kwargs):
   value=original_config(*args,**kwargs);assert value.type=='smolvla';value.vlm_model_name=str(backbone);return value
  deployment.PreTrainedConfig.from_pretrained=local_config
  original_policy=SmolVLAPolicy.from_pretrained;calls=[]
  def strict_policy(*args,**kwargs):
   kwargs['strict']=True;policy=original_policy(*args,**kwargs)
   original_predict=policy.predict_action_chunk
   def checked_predict(*args,**kwargs):
    value=original_predict(*args,**kwargs)
    assert value.device.type=='cuda' and torch.isfinite(value).all()
    calls.append(dict(device=str(value.device),shape=list(value.shape)))
    (a.output/'gpu-calls.json').write_text(json.dumps(calls))
    return value
   policy.predict_action_chunk=checked_predict
   return policy
  SmolVLAPolicy.from_pretrained=strict_policy
  original_load=server.load_deployment
  def checked_load(config):
   runner,identity=original_load(config)
   assert all(x.device.type=='cuda' for x in runner.policy.parameters())
   runtime=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,zenoh=importlib.metadata.version('eclipse-zenoh'),strict_checkpoint_loading=True,checkpoint_revision=assets['lerobot/smolvla_base']['revision'],backbone_revision=assets['HuggingFaceTB/SmolVLM2-500M-Video-Instruct']['revision'],source_commit=SOURCE,policy_config=dataclasses.asdict(runner.policy.config),server_config=dataclasses.asdict(config),parameter_dtypes=sorted({str(x.dtype) for x in runner.policy.parameters()}),seed=42,blas='hipBLAS/rocBLAS via cublas Torch API',artifact_identity=identity)
   (a.output/'server-ready.json').write_text(json.dumps(runtime,indent=2,default=str));return runner,identity
  server.load_deployment=checked_load
  inspect.unwrap(server.serve)(cfg);return
 from lerobot.datasets import LeRobotDataset
 from lerobot.remote_inference.client import RemoteClient
 from lerobot.policies.rtc.action_queue import QueueSnapshot
 dataset=LeRobotDataset('lerobot/svla_so100_pickplace',root=dataset_root,revision=DATA_REV,episodes=[0],video_backend='pyav')
 raw=dataset[0];observation={'observation.state':raw['observation.state'].numpy().astype(np.float32)}
 for native,canonical in [('top','camera1'),('wrist','camera2')]:
  x=raw['observation.images.'+native].numpy();assert x.shape[0]==3 and 0<=x.min()<=x.max()<=1
  observation['observation.images.'+canonical]=np.rint(x.transpose(1,2,0)*255).astype(np.uint8)
 hashes={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in observation.items()}
 (a.output/'server-config.json').write_text(json.dumps(dataclasses.asdict(cfg),indent=2,default=str))
 log=(a.output/'server.log').open('w');client=None
 command=[sys.executable,str(Path(__file__).resolve()),'--work-root',str(a.work_root),'--models-root',str(a.models_root),'--data-root',str(a.data_root),'--output',str(a.output),'--port',str(a.port),'--server']
 process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
 latencies=[]
 try:
  until=time.monotonic()+240
  while not (a.output/'server-ready.json').exists():
   if process.poll() is not None:raise RuntimeError('Native server exited before readiness; see server.log')
   if time.monotonic()>until:raise TimeoutError('Native server warmup deadline')
   time.sleep(.25)
  remote=RemoteInferenceConfig(endpoint=endpoint,deployment=cfg.deployment,semantics=SEMANTICS,mode='chunk',chunk_merge='append',encoding='raw',handshake_timeout_s=30.,action_timeout_s=180.,max_observation_age_s=180.)
  client=RemoteClient.connect(remote)
  client.admit(features=tuple(features),action_feature=action,semantics=SEMANTICS,action_interval=1/30,mode='chunk')
  for i in range(3):
   if i:client.control('reset',client.generation+1)
   snapshot=ObservationSnapshot(observation,capture_time=time.monotonic(),task=raw['task'],observation_id='pickplace-episode0-frame0')
   queue=QueueSnapshot(generation=client.generation,cursor=0,index=0,model_actions=None,canonical_actions=None,provenance=())
   request=ChunkRequest(observation=snapshot,continuation=queue,request_id=uuid4().hex,generation=client.generation,mode=ExecutionMode.CHUNK,delay=0,submitted_at=time.monotonic())
   start=time.perf_counter();chunk=client.infer(request);latencies.append(time.perf_counter()-start)
   values=np.asarray(chunk.canonical_actions);assert values.shape==(50,6) and values.dtype==np.float32 and np.isfinite(values).all()
   np.save(a.output/f'actions-{i}.npy',values)
 finally:
  if client is not None:client.close()
  if process.poll() is None:
   process.terminate()
   try:process.wait(timeout=30)
   except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
  log.close()
 assert len(latencies)==3 and process.poll() is not None
 runtime=json.loads((a.output/'server-ready.json').read_text());calls=json.loads((a.output/'gpu-calls.json').read_text());assert len(calls)==5
 result=dict(status='SERVING_SMOKE_PASS',model='smolvla',transport='Publisher native Zenoh',publisher_native_model_server=True,handler='lerobot_policy_server.serve -> PolicyRunner -> SmolVLAPolicy.predict_action_chunk',requests=3,response_shape=[50,6],responses_finite=True,model_loaded_once=True,server_stopped=True,runtime=runtime,gpu_calls=calls,dataset=dict(uri='lerobot/svla_so100_pickplace',revision=DATA_REV,episodes=[0],frame_index=0,feature_sha256=hashes,task=raw['task'],camera_binding={'top':'camera1','wrist':'camera2'},omitted_camera='camera3, allowed by native camera-subset contract'),diagnostic_client_latency_s=latencies,throughput_benchmark='NOT_RUN',task_quality_evaluation='NOT_RUN')
 (a.output/'result.json').write_text(json.dumps(result,indent=2,default=str));print(json.dumps(result,indent=2,default=str),flush=True)

if __name__=='__main__':main()
