"""Serve SimLingo driving inference with its native recorded-input collator."""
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
sys.path[:0]=[str(a.work_root/'sources/simlingo'),str(a.work_root/'sources/openpi/src'),
              str(a.work_root/'sources/openpi/packages/openpi-client/src')]
os.environ['TORCH_COMPILE_DISABLE']='1'
import numpy as np
from openpi_client import msgpack_numpy

if a.server:
    import torch
    import hashlib
    import hydra
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from simlingo_training.utils.custom_types import DrivingInput,LanguageLabel
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    assert torch.version.hip and torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    asset=json.loads((a.work_root/'artifacts/simlingo-model-assets.json').read_text())
    backbone=json.loads((a.work_root/'artifacts/internvl2-1b-model-assets.json').read_text())
    prepared=json.loads((a.work_root/'artifacts/simlingo-prepared-input.json').read_text())
    checkpoint=a.models_root/asset['storage_relative']/'simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt'
    cfg=OmegaConf.load(a.models_root/asset['storage_relative']/'simlingo/.hydra/config.yaml')
    cfg.model.vision_model.use_global_img=cfg.data_module.use_global_img
    cfg.model.vision_model.variant=str(a.models_root/backbone['storage_relative'])
    cfg.model.language_model.variant=cfg.model.vision_model.variant
    processor=AutoProcessor.from_pretrained(cfg.model.vision_model.variant,trust_remote_code=True)
    tokenizer=processor.tokenizer if hasattr(processor,'tokenizer') else processor
    tokenizer.add_special_tokens({'additional_special_tokens':['<WAYPOINTS>','<WAYPOINTS_DIFF>',
      '<ORG_WAYPOINTS_DIFF>','<ORG_WAYPOINTS>','<WAYPOINT_LAST>','<ROUTE>','<ROUTE_DIFF>','<TARGET_POINT>']})
    tokenizer.padding_side='left'
    dtype=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model=hydra.utils.instantiate(cfg.model,cfg_data_module=cfg.data_module,
                processor=processor,cache_dir=str(a.models_root/'huggingface'),_recursive_=False)
    finally:torch.set_default_dtype(dtype)
    receipt=model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    assert not receipt.missing_keys and not receipt.unexpected_keys
    model=model.to('cuda:0').eval()
    assert all(t.device.type=='cuda' for t in model.parameters())
    input_path=a.data_root/prepared['input_relative']
    assert hashlib.sha256(input_path.read_bytes()).hexdigest()==prepared['input_sha256']
    inputs=torch.load(input_path,map_location='cpu',weights_only=False)
    assert isinstance(inputs,DrivingInput)
    def wire(value):
        if isinstance(value,torch.Tensor):
            return value.detach().float().cpu().numpy() if value.is_floating_point() else value.cpu().numpy()
        if hasattr(value,'_asdict'):return {k:wire(v) for k,v in value._asdict().items()}
        if isinstance(value,dict):return {str(k):wire(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [wire(v) for v in value]
        return value
    payload=wire(inputs)
    (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
    def tensor(value):
        return torch.as_tensor(value,device='cuda:0') if isinstance(value,np.ndarray) else value
    def label(data):
        values={k:tensor(v) for k,v in data.items()}
        if values.get('placeholder_values') is not None:
            values['placeholder_values']=[{int(k) if str(k).lstrip('-').isdigit() else k:v
               for k,v in mapping.items()} for mapping in values['placeholder_values']]
        return LanguageLabel(**values)
    class Policy:
        def infer(self,request):
            values={k:tensor(v) for k,v in request.items() if k not in ['prompt','prompt_inference']}
            values['camera_images']=values['camera_images'].bfloat16()
            assert list(values['camera_images'].shape)==prepared['camera_shape']
            values['prompt']=label(request['prompt'])
            values['prompt_inference']=label(request['prompt_inference'])
            observation=DrivingInput(**values)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                speed,route,language=model(observation)
            torch.cuda.synchronize()
            speed=speed.detach().float().cpu().numpy()
            route=route.detach().float().cpu().numpy()
            assert speed.shape==(1,10,2) and route.shape==(1,20,2)
            assert np.isfinite(speed).all() and np.isfinite(route).all()
            return {'actions':speed,'route':route,'language':language}
    ready=dict(device=props.name,architecture=props.gcnArchName,visible_gpus=1,
               torch=torch.__version__,hip=torch.version.hip,checkpoint_revision=asset['revision'],
               backbone_revision=backbone['revision'],checkpoint_load_clean=True,
               input_dataset='RenzKa/simlingo',dataset_revision=prepared['revision'],
               route=prepared['selected_route'],measurement_frame=prepared['measurement_frame'],
               sample_index=0,input_sha256=prepared['input_sha256'],camera_shape=prepared['camera_shape'],
               fixture='Native Data_Driving and DataModule.dl_collate_fn, inference prompt only',
               seed=42,precision=sorted({str(p.dtype) for p in model.parameters()}),autocast='bfloat16',
               compile=False,max_new_language_tokens=100,driving_only=True,
               model_config=OmegaConf.to_container(cfg.model,resolve=True),pid=os.getpid())
    ready['model_config']['vision_model']['variant']=backbone['storage_relative']
    ready['model_config']['language_model']['variant']=backbone['storage_relative']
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
            assert process.poll() is None,'SimLingo server exited; inspect server.log'
            try:
                client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,
                               ping_interval=None,ping_timeout=None)
                break
            except OSError:time.sleep(1)
        else:raise TimeoutError('SimLingo server readiness timeout')
        with client:
            ready=msgpack_numpy.unpackb(client.recv(timeout=30))
            payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
            for _ in range(3):
                start=time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response=msgpack_numpy.unpackb(client.recv(timeout=240))
                action=np.asarray(response['actions'])
                assert action.shape==(1,10,2) and np.isfinite(action).all()
                route=np.asarray(response['route'])
                assert route.shape==(1,20,2) and np.isfinite(route).all()
                latencies.append(time.perf_counter()-start)
    finally:
        if process.poll() is None:process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model='simlingo',transport='WebSocket',
            handler='OpenPI transport adapter around native SimLingo DrivingModel.forward',
            publisher_native_model_server=False,requests=3,model_loaded_once=True,
            response_shape=[1,10,2],route_shape=[1,20,2],responses_finite=True,runtime=ready,
            diagnostic_client_latency_s=latencies,server_stopped=True,
            throughput_benchmark='NOT_RUN',task_success_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
