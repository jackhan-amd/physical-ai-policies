"""Serve DiT4DiT through its publisher WebSocket server and LIBERO client fixture."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--work-root', type=Path, required=True)
p.add_argument('--asset-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--server', action='store_true')
p.add_argument('--port', type=int)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
source = a.work_root / 'sources/faster-action-models'
tree = source / 'src/dit4dit-baseline'
sys.path[:0] = [str(tree), str(source / 'DiT4DiT'), str(source / 'scripts'),
                str(tree / 'deployment/model_server')]
from tools import msgpack_numpy
import numpy as np

if a.server:
    import torch
    import yaml
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    os.environ.update(DIT4DIT_INFER_STEPS='2', GEAK_ACTION_COMPILE='0',
                      GEAK_COSMOS_COMPILE='0', GEAK_VAE_T1='0', GEAK_ACTION_BF16='0',
                      TORCH_COMPILE_DISABLE='1')
    original = a.asset_root / 'dit4dit/dit4dit_libero'
    stage = a.output / 'checkpoint-config'
    (stage / 'final_model').mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((original / 'config.yaml').read_text())
    config['framework']['cosmos25']['base_model'] = str(a.asset_root / 'cosmos-diffusers-base')
    (stage / 'config.yaml').write_text(yaml.safe_dump(config))
    for name in ['dataset_statistics.json']:
        (stage / name).write_bytes((original / name).read_bytes())
    weights = stage / 'final_model/pytorch_model.pt'
    if not weights.exists():
        weights.symlink_to(original / 'final_model/pytorch_model.pt')
    import dit4dit_step_override
    from DiT4DiT.model.framework.base_framework import baseframework
    model = baseframework.from_pretrained(str(weights)).to('cuda').eval()
    assert all(v.device.type == 'cuda' for v in model.parameters())
    assert model.action_model.num_inference_timesteps == 2
    helper = runpy.run_path(str(source / 'scripts/dit4dit_latency_worker.py'),
                            run_name='publisher_fixture_helpers')
    payload = helper['capture_request']('libero', str(tree), str(weights), np)
    (a.output / 'fixture.msgpack').write_bytes(msgpack_numpy.packb(payload))
    # The capture helper intercepts the client only while forming its request.
    # Actual inference below runs through the publisher server with trained weights.
    ready = dict(device=props.name, architecture=props.gcnArchName,
                 torch=torch.__version__, hip=torch.version.hip, visible_gpus=1,
                 denoising_steps=2, action_horizon=8, fixture_seed=0, model_seed=42,
                 precision=sorted({str(v.dtype) for v in model.parameters()}), compile=False,
                 image_shape=[224, 448, 3], state_shape=[1, 16],
                 fixture='scripts/dit4dit_latency_worker.py:capture_request libero',
                 synthetic_input=True, checkpoint_load_clean=True, pid=os.getpid())
    (a.output / 'server-ready.json').write_text(json.dumps(ready, indent=2))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    WebsocketPolicyServer(model, host='127.0.0.1', port=a.port, metadata=ready).serve_forever()
    raise SystemExit(0)

from websockets.sync.client import connect
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
cmd = [sys.executable, __file__, '--server', '--port', str(port), '--work-root', str(a.work_root),
       '--asset-root', str(a.asset_root), '--output', str(a.output)]
latencies, shapes = [], []
with (a.output / 'server.log').open('w') as log:
    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            assert process.poll() is None, 'Server exited; inspect server.log'
            try:
                client = connect(f'ws://127.0.0.1:{port}', open_timeout=1, max_size=None,
                                 ping_interval=None, ping_timeout=None)
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError('Model server did not become ready')
        with client:
            ready = msgpack_numpy.unpackb(client.recv(timeout=30))
            payload = msgpack_numpy.unpackb((a.output / 'fixture.msgpack').read_bytes())
            payload.update(type='infer', request_id='upstream-fixture')
            for _ in range(3):
                start = time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response = msgpack_numpy.unpackb(client.recv(timeout=240))
                assert response['ok'], response
                action = np.asarray(response['data']['normalized_actions'])
                assert action.shape[-2:] == (8, 8) and np.isfinite(action).all()
                latencies.append(time.perf_counter() - start)
                shapes.append(list(action.shape))
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
record = dict(status='SERVING_SMOKE_PASS', model='dit4dit', transport='WebSocket',
              server='Pinned DiT4DiT WebsocketPolicyServer',
              adapter='Native DiT4DiT predict_action, publisher LIBERO client fixture',
              synthetic_input=True, requests=3, model_loaded_once=True,
              response_shapes=shapes, responses_finite=True,
              diagnostic_client_latency_s=latencies, runtime=ready,
              throughput_benchmark='NOT_RUN', task_success_evaluation='NOT_RUN',
              server_stopped=process.poll() is not None)
(a.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
