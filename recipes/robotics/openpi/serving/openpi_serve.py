"""Exercise publisher OpenPI WebSocket serving with its ALOHA example."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--work-root', type=Path, required=True)
p.add_argument('--models-root', type=Path, required=True)
p.add_argument('--model', choices=['pi0', 'pi05'], required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--server', action='store_true')
p.add_argument('--port', type=int)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
os.environ['OPENPI_DATA_HOME'] = str(a.models_root / 'openpi')
os.environ['JAX_PLATFORMS'] = 'cpu'  # Tree utilities only; actual policy must use HIP PyTorch.
os.environ['TORCH_COMPILE_DISABLE'] = '1'
import numpy as np
from openpi_client import msgpack_numpy

if a.server:
    import torch
    import safetensors.torch
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training import config
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    pointer = json.loads((a.work_root / f'artifacts/{a.model}-checkpoint.json').read_text())
    checkpoint = a.models_root / pointer['checkpoint_relative'] / 'pytorch-bfloat16'
    cfg = config.get_config(f'{a.model}_aloha')
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    native_load = safetensors.torch.load_model
    checked = []

    def checked_load(*args, **kwargs):
        missing, unexpected = native_load(*args, **kwargs)
        assert not missing and not unexpected, (missing, unexpected)
        checked.append(True)
        return missing, unexpected

    safetensors.torch.load_model = checked_load
    policy = policy_config.create_trained_policy(cfg, checkpoint,
                 sample_kwargs={'num_steps': 10}, pytorch_device='cuda:0')
    safetensors.torch.load_model = native_load
    assert checked and policy._is_pytorch_model
    assert all(t.device.type == 'cuda' for t in policy._model.parameters())
    ready = dict(device=props.name, architecture=props.gcnArchName, visible_gpus=1,
                 torch=torch.__version__, hip=torch.version.hip, policy_backend='pytorch-rocm',
                 checkpoint_manifest_sha256=pointer['revision_sha256'], checkpoint_load_clean=True,
                 configuration=cfg.name, model_config=dataclasses.asdict(cfg.model),
                 normalization_asset='trossen', denoising_steps=10, compile=False,
                 fixture='openpi.policies.aloha_policy.make_aloha_example',
                 fixture_seed=42, model_seed=42, synthetic_input=True, pid=os.getpid())
    (a.output / 'server-ready.json').write_text(json.dumps(ready, indent=2, default=str))
    WebsocketPolicyServer(policy, host='127.0.0.1', port=a.port, metadata=ready).serve_forever()
    raise SystemExit(0)

from websockets.sync.client import connect
from openpi.policies.aloha_policy import make_aloha_example
np.random.seed(42)
payload = make_aloha_example()
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
cmd = [sys.executable, __file__, '--server', '--port', str(port), '--model', a.model,
       '--work-root', str(a.work_root), '--models-root', str(a.models_root), '--output', str(a.output)]
latencies, shapes = [], []
with (a.output / 'server.log').open('w') as log:
    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            assert process.poll() is None, 'Model server exited; inspect server.log'
            try:
                client = connect(f'ws://127.0.0.1:{port}', open_timeout=1, max_size=None,
                                 ping_interval=None, ping_timeout=None)
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError('OpenPI server did not become ready')
        with client:
            ready = msgpack_numpy.unpackb(client.recv(timeout=30))
            for _ in range(3):
                start = time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response = msgpack_numpy.unpackb(client.recv(timeout=240))
                action = np.asarray(response['actions'])
                assert action.shape == (50, 14) and np.isfinite(action).all()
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
record = dict(status='SERVING_SMOKE_PASS', model=a.model, transport='WebSocket',
              handler='Pinned OpenPI WebsocketPolicyServer and PyTorch Policy.infer',
              synthetic_input=True, requests=3, model_loaded_once=True,
              responses_finite=True, response_shapes=shapes, runtime=ready,
              diagnostic_client_latency_s=latencies, server_stopped=True,
              throughput_benchmark='NOT_RUN', task_success_evaluation='NOT_RUN')
(a.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
