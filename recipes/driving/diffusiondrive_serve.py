"""Serve native DiffusionDrive inference with recorded NAVSIM features."""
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
sys.path[:0]=[str(a.work_root/'sources/diffusiondrive'),str(a.work_root/'sources/openpi/src'),
              str(a.work_root/'sources/openpi/packages/openpi-client/src')]
import numpy as np
from openpi_client import msgpack_numpy

if a.server:
    import torch
    import dataclasses
    import pickle
    from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
    from navsim.common.dataclasses import AgentInput
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    assert torch.version.hip and torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    pointer=json.loads((a.work_root/'artifacts/diffusiondrive-model-assets.json').read_text())
    checkpoint=a.models_root/pointer['storage_relative']/'diffusiondrive_navsim_88p1_PDMS'
    backbone=json.loads((a.work_root/'artifacts/resnet34-model-assets.json').read_text())
    anchor=json.loads((a.work_root/'artifacts/diffusiondrive-anchors.json').read_text())
    cfg=TransfuserConfig(bkb_path=str(a.models_root/backbone['storage_relative']/'model.safetensors'),
                         plan_anchor_path=str(a.models_root/anchor['storage_relative']))
    native_load=torch.load
    def trusted_checkpoint_load(path,*args,**kwargs):
        if isinstance(path,(str,Path)) and Path(path).resolve()==checkpoint.resolve():
            kwargs['weights_only']=False  # Released publisher Lightning checkpoint.
        return native_load(path,*args,**kwargs)
    torch.load=trusted_checkpoint_load
    agent=TransfuserAgent(config=cfg,lr=1e-4,checkpoint_path=str(checkpoint))
    agent.initialize()  # Native strict state-dict load after construction.
    torch.load=native_load
    agent=agent.to('cuda:0').eval()
    assert all(t.device.type=='cuda' for t in agent.parameters())
    case=json.loads((a.work_root/'artifacts/openscene-mini-recorded-case.json').read_text())
    root=a.data_root/case['case_relative']/'openscene-v1.1'
    metadata=root/'meta_datas/mini'/f"{case['selected_log']}.pkl"
    with metadata.open('rb') as stream:frames=pickle.load(stream)
    observation=AgentInput.from_scene_dict_list(frames[:4],root/'sensor_blobs/mini',
                     num_history_frames=4,sensor_config=agent.get_sensor_config())
    features={}
    for builder in agent.get_feature_builders():features.update(builder.compute_features(observation))
    payload={k:v.detach().cpu().numpy()[None,...] for k,v in features.items()}
    assert payload and all(np.isfinite(v).all() for v in payload.values())
    (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
    class Policy:
        def infer(self,request):
            tensors={k:torch.as_tensor(np.asarray(v),device='cuda:0') for k,v in request.items()}
            assert set(tensors)==set(features)
            with torch.inference_mode():prediction=agent(tensors)
            torch.cuda.synchronize()
            trajectory=prediction['trajectory'].detach().float().cpu().numpy()
            assert trajectory.shape==(1,8,3) and np.isfinite(trajectory).all(),trajectory.shape
            return {'actions':trajectory}
    def jsonsafe(value):
        if isinstance(value,dict):return {str(k):jsonsafe(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [jsonsafe(v) for v in value]
        if isinstance(value,np.ndarray):return value.tolist()
        if value is None or isinstance(value,(str,int,float,bool)):return value
        return str(value)
    effective=jsonsafe(dataclasses.asdict(cfg))
    effective['bkb_path']=backbone['storage_relative']+'/model.safetensors'
    effective['plan_anchor_path']=anchor['storage_relative']
    ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,
               torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=pointer['revision'],
               checkpoint_load_clean=True,input_dataset='OpenDriveLab/OpenScene',
               dataset_revision=case['revision'],log=case['selected_log'],frame_indices=[0,1,2,3],
               input_feature_shapes={k:list(v.shape) for k,v in payload.items()},
               input_boundary='Recorded observations processed by native feature builders before transport',
               model_config=effective,seed=42,precision='float32',pid=os.getpid())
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
            assert process.poll() is None,'DiffusionDrive server exited; inspect server.log'
            try:
                client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,
                               ping_interval=None,ping_timeout=None)
                break
            except OSError:time.sleep(1)
        else:raise TimeoutError('DiffusionDrive server readiness timeout')
        with client:
            ready=msgpack_numpy.unpackb(client.recv(timeout=30))
            payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
            for _ in range(3):
                start=time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response=msgpack_numpy.unpackb(client.recv(timeout=240))
                action=np.asarray(response['actions'])
                assert action.shape==(1,8,3) and np.isfinite(action).all()
                latencies.append(time.perf_counter()-start)
    finally:
        if process.poll() is None:process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model='diffusiondrive',transport='WebSocket',
            handler='OpenPI transport adapter around native DiffusionDrive Agent.forward',
            publisher_native_model_server=False,requests=3,model_loaded_once=True,
            response_shape=[1,8,3],responses_finite=True,runtime=ready,
            diagnostic_client_latency_s=latencies,server_stopped=True,
            throughput_benchmark='NOT_RUN',task_success_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
