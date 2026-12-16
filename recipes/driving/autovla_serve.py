"""Serve native AutoVLA inference with recorded NAVSIM camera histories."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--models-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
p.add_argument('--server',action='store_true')
p.add_argument('--port',type=int)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ['HF_HUB_CACHE']=str(a.models_root/'huggingface/hub')
sys.path[:0]=[str(a.work_root/'sources/autovla/navsim'),str(a.work_root/'sources/autovla'),str(a.work_root/'sources/openpi/src'),
              str(a.work_root/'sources/openpi/packages/openpi-client/src')]
import numpy as np
from openpi_client import msgpack_numpy

if a.server:
    import torch
    import pickle
    import yaml
    from navsim.agents.autovla_agent import AutoVLAAgent
    from navsim.agents.vla_agent import VlaAgentFeatureBuilder
    from navsim.common.dataclasses import AgentInput
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    assert torch.version.hip and torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    source=a.work_root/'sources/autovla'
    pointer=json.loads((a.work_root/'artifacts/autovla-checkpoint.json').read_text())
    checkpoint=a.models_root/pointer['checkpoint_relative']/'AutoVLA_PDMS_89.ckpt'
    backbone=json.loads((a.work_root/'artifacts/autovla-backbone-model-assets.json').read_text())
    cfg=yaml.safe_load((source/'config/training/qwen2.5-vl-3B-nuplan-grpo-cot.yaml').read_text())
    cfg['model']['pretrained_model_path']=str(a.models_root/backbone['storage_relative'])
    cfg['model']['codebook_cache_path']=str(source/'codebook_cache/agent_vocab.pkl')
    config_path=a.output/'native-config.yaml'
    config_path.write_text(yaml.safe_dump(cfg))
    native_load=torch.load
    def trusted_checkpoint_load(path,*args,**kwargs):
        if isinstance(path,(str,Path)) and Path(path).resolve()==checkpoint.resolve():
            kwargs['weights_only']=False
        return native_load(path,*args,**kwargs)
    torch.load=trusted_checkpoint_load
    agent=AutoVLAAgent(trajectory_sampling=TrajectorySampling(time_horizon=5,interval_length=0.5),
                       checkpoint_path=str(checkpoint),sensor_data_path=None,
                       codebook_cache_path=str(source/'codebook_cache/agent_vocab.pkl'),
                       lora_conf={'use_lora':False},config_path=str(config_path),device='cuda:0')
    original_state_load=torch.nn.Module.load_state_dict
    checked=[]
    def audited_load(module,state_dict,*args,**kwargs):
        receipt=original_state_load(module,state_dict,*args,**kwargs)
        if module is agent.autovla:
            assert not receipt.missing_keys and not receipt.unexpected_keys,receipt
            checked.append(True)
        return receipt
    torch.nn.Module.load_state_dict=audited_load
    agent.initialize()
    torch.nn.Module.load_state_dict=original_state_load
    torch.load=native_load
    assert checked and all(t.device.type=='cuda' for t in agent.autovla.parameters())
    case=json.loads((a.work_root/'artifacts/openscene-mini-recorded-case.json').read_text())
    root=a.data_root/case['case_relative']/'openscene-v1.1'
    with (root/'meta_datas/mini'/f"{case['selected_log']}.pkl").open('rb') as stream:frames=pickle.load(stream)
    blob_root=root/'sensor_blobs/mini'
    observation=AgentInput.from_scene_dict_list(frames[:4],blob_root,num_history_frames=4,
                                               sensor_config=agent.get_sensor_config())
    features=VlaAgentFeatureBuilder().compute_features(observation)
    # Same path extraction as the supplied NuplanCoTAnnotationDataset.__getitem__.
    # The native nuPlan path uses left/right cameras for its side videos.
    images=features['images']
    payload={'vehicle_velocity':features['vehicle_velocity'],
             'vehicle_acceleration':features['vehicle_acceleration'],
             'driving_command':features['driving_command'],
             'images':{key:[str(cam.camera_path) for cam in images[source_key]]
                       for key,source_key in [('front_camera','front_camera'),
                                              ('front_left_camera','left_camera'),
                                              ('front_right_camera','right_camera')]}}
    (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
    class Policy:
        def infer(self,request):
            features=dict(request,sensor_data_path=str(blob_root))
            with torch.inference_mode():poses,reasoning=agent.autovla.predict(features)
            torch.cuda.synchronize()
            if isinstance(poses,torch.Tensor):poses=poses.detach().float().cpu().numpy()
            poses=np.asarray(poses)
            assert poses.shape==(10,3) and np.isfinite(poses).all(),poses.shape
            return {'actions':poses,'reasoning':reasoning}
    effective={'model':dict(cfg['model']),'inference':cfg['inference']}
    effective['model']['pretrained_model_path']=backbone['storage_relative']
    effective['model']['codebook_cache_path']='codebook_cache/agent_vocab.pkl'
    effective['model']['sft_model_path']='Not read during this inference path'
    ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,
               torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=pointer['revision'],
               checkpoint_load_clean=True,backbone_revision=backbone['revision'],
               input_dataset='OpenDriveLab/OpenScene',dataset_revision=case['revision'],
               log=case['selected_log'],frame_indices=[0,1,2,3],camera_count=3,
               history_frequency_hz=2,seed=42,precision='bfloat16',lora=False,
               model_config=effective,input_boundary='Native recorded features and camera paths',pid=os.getpid())
    (a.output/'server-ready.json').write_text(json.dumps(ready,indent=2))
    WebsocketPolicyServer(Policy(),host='127.0.0.1',port=a.port,metadata=ready).serve_forever()
    raise SystemExit(0)

from websockets.sync.client import connect
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
cmd=[sys.executable,__file__,'--server','--port',str(port),'--work-root',str(a.work_root),
     '--models-root',str(a.models_root),'--data-root',str(a.data_root),'--output',str(a.output)]
latencies=[]
with (a.output/'server.log').open('w') as log:
    process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            assert process.poll() is None,'AutoVLA server exited; inspect server.log'
            try:
                client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,
                               ping_interval=None,ping_timeout=None)
                break
            except OSError:time.sleep(1)
        else:raise TimeoutError('AutoVLA server readiness timeout')
        with client:
            ready=msgpack_numpy.unpackb(client.recv(timeout=30))
            payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
            for _ in range(3):
                start=time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response=msgpack_numpy.unpackb(client.recv(timeout=240))
                action=np.asarray(response['actions'])
                assert action.shape==(10,3) and np.isfinite(action).all()
                latencies.append(time.perf_counter()-start)
    finally:
        if process.poll() is None:process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model='autovla',transport='WebSocket',
            handler='OpenPI transport adapter around native AutoVLA.predict',
            publisher_native_model_server=False,requests=3,model_loaded_once=True,
            response_shape=[10,3],responses_finite=True,runtime=ready,
            diagnostic_client_latency_s=latencies,server_stopped=True,
            throughput_benchmark='NOT_RUN',task_success_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
