"""Serve native Octo inference using the pinned OpenPI WebSocket transport."""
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
p.add_argument('--server',action='store_true')
p.add_argument('--port',type=int)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
os.environ['JAX_PLATFORMS']='rocm'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ['HF_HUB_CACHE']=str(a.models_root/'huggingface/hub')
sys.path[:0]=[str(a.work_root/'sources/octo'),str(a.work_root/'sources/openpi/src'),
              str(a.work_root/'sources/openpi/packages/openpi-client/src')]
import numpy as np
from openpi_client import msgpack_numpy

if a.server:
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    import jax
    # Upstream uses the removed annotation name; runtime arrays are unchanged.
    if not hasattr(jax.random, "KeyArray"):
        jax.random.KeyArray = jax.Array
    from octo.model.octo_model import OctoModel
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    devices=jax.devices()
    assert len(devices)==1 and devices[0].platform=='gpu',devices
    device=devices[0]
    # This ROCm plugin reports a generic product name for Instinct. Verify the
    # marketing name and ISA independently rather than relabeling that string.
    hardware = subprocess.check_output(['rocminfo'], text=True)
    import re
    assert re.search(r'Marketing Name:\s+AMD Instinct', hardware)
    assert 'gfx942' in hardware
    assert 'rocm' in device.client.platform_version.lower(),device.client.platform_version
    pointer=json.loads((a.work_root/'artifacts/octo-checkpoint.json').read_text())
    checkpoint=a.models_root/pointer['checkpoint_relative']
    model=OctoModel.load_pretrained(str(checkpoint))
    model=model.replace(params=jax.device_put(model.params,device))
    assert jax.tree_util.tree_leaves(model.params)
    assert all(x.device.platform=='gpu' for x in jax.tree_util.tree_leaves(model.params))
    # Use the serialized batch released with the actual checkpoint.
    batch=model.example_batch
    payload={'observation':batch['observation'],'task':batch['task']}
    (a.output/'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
    stats_key='bridge_dataset' if 'bridge_dataset' in model.dataset_statistics else next(iter(model.dataset_statistics))
    stats=model.dataset_statistics[stats_key]['action']
    calls=[]

    class Policy:
        def infer(self,obs):
            observation=jax.tree_util.tree_map(lambda x:jax.device_put(np.asarray(x),device),obs['observation'])
            task=jax.tree_util.tree_map(lambda x:jax.device_put(np.asarray(x),device),obs['task'])
            actions=model.sample_actions(observation,task,rng=jax.random.PRNGKey(42),
                                         unnormalization_statistics=stats)
            actions.block_until_ready()
            array=np.asarray(actions)
            assert array.shape==(1,4,7) and np.isfinite(array).all(),array.shape
            calls.append(True)
            return {'actions':array}

    ready=dict(device='AMD Instinct', reported_device_kind=device.device_kind,
               architecture='gfx942', hardware_check='rocminfo marketing name and ISA',platform=device.platform,
               platform_version=device.client.platform_version,visible_gpus=1,jax=jax.__version__,
               checkpoint_revision=pointer['revision'],fixture='Checkpoint example_batch.msgpack',
               fixture_origin='Publisher serialized batch; no task-quality claim',seed=42,
               normalization_dataset=stats_key,parameter_arrays_on_gpu=True,pid=os.getpid(),
               model_config=model.config['model'])
    (a.output/'server-ready.json').write_text(json.dumps(ready,indent=2,default=str))
    WebsocketPolicyServer(Policy(),host='127.0.0.1',port=a.port,metadata=ready).serve_forever()
    raise SystemExit(0)

from websockets.sync.client import connect
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
cmd=[sys.executable,__file__,'--server','--port',str(port),'--work-root',str(a.work_root),
     '--models-root',str(a.models_root),'--output',str(a.output)]
latencies=[]
with (a.output/'server.log').open('w') as log:
    process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            assert process.poll() is None,'Octo server exited; inspect server.log'
            try:
                client=connect(f'ws://127.0.0.1:{port}',open_timeout=1,max_size=None,
                               ping_interval=None,ping_timeout=None)
                break
            except OSError:time.sleep(1)
        else:raise TimeoutError('Octo server readiness timeout')
        with client:
            ready=msgpack_numpy.unpackb(client.recv(timeout=30))
            payload=msgpack_numpy.unpackb((a.output/'fixture.msgpack').read_bytes())
            for _ in range(3):
                start=time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response=msgpack_numpy.unpackb(client.recv(timeout=240))
                action=np.asarray(response['actions'])
                assert action.shape==(1,4,7) and np.isfinite(action).all()
                latencies.append(time.perf_counter()-start)
    finally:
        if process.poll() is None:process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=10)
record=dict(status='SERVING_SMOKE_PASS',model='octo',transport='WebSocket',
            handler='OpenPI transport adapter around native OctoModel.sample_actions',
            publisher_native_model_server=False,requests=3,model_loaded_once=True,
            response_shape=[1,4,7],responses_finite=True,runtime=ready,
            diagnostic_client_latency_s=latencies,server_stopped=True,
            throughput_benchmark='NOT_RUN',task_success_evaluation='NOT_RUN')
(a.output/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
