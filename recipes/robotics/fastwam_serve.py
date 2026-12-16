"""Serve FastWAM through the pinned publisher WebSocket server and fixture."""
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
sys.path[:0] = [str(source / 'src/fastwam-baseline'),
                str(source / 'DiT4DiT/deployment/model_server')]
from tools import msgpack_numpy
import numpy as np

if a.server:
    import torch
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    os.chdir(a.work_root)
    cp = a.work_root / 'checkpoints'
    cp.mkdir(exist_ok=True)
    wan = cp / 'Wan-AI'
    if not wan.exists():
        wan.symlink_to(a.asset_root / 'Wan-AI', target_is_directory=True)
    os.environ.update(FWE_CKPT=str(a.asset_root / 'fastwam/libero_uncond_2cam224.pt'),
                      FWE_CONFIG_DIR=str(source / 'FastWAM/configs_baseline'),
                      MOT_COMPILE_MODE='off', VAE_COMPILE='0', FWE_NAIVE_COMPILE='0',
                      TORCH_COMPILE_DISABLE='1',
                      FWE_STEPS='2', FWE_WARMUP='0', FWE_ITERS='1', FWE_STAGE_ITERS='0')
    helper = runpy.run_path(str(source / 'geak/task/scripts/episode_perf.py'),
                             run_name='publisher_fixture_helpers')
    original_load = torch.nn.Module.load_state_dict
    loads = []

    def audited_load(module, state_dict, *values, **options):
        receipt = original_load(module, state_dict, *values, **options)
        assert not receipt.missing_keys and not receipt.unexpected_keys, receipt
        loads.append(type(module).__name__)
        return receipt

    torch.nn.Module.load_state_dict = audited_load
    model = helper['load_model']()
    assert loads, 'No checkpoint state was loaded'
    torch.nn.Module.load_state_dict = original_load
    assert all(t.device.type == 'cuda' for t in model.parameters())
    fixture = helper['build_inputs'](model)
    keys = ['image', 'context', 'mask', 'proprio']
    arrays = {k: v.detach().float().cpu().numpy() if v.is_floating_point()
              else v.detach().cpu().numpy() for k, v in zip(keys, fixture) if v is not None}
    np.savez(a.output / 'fixture.npz', **arrays)

    class Policy:
        def predict_action(self, **request):
            values = []
            for key, template in zip(keys, fixture):
                if template is None:
                    values.append(None)
                    continue
                array = np.asarray(request[key])
                assert list(array.shape) == list(template.shape), key
                assert np.isfinite(array).all(), key
                values.append(torch.as_tensor(array, device='cuda', dtype=template.dtype))
            with torch.inference_mode():
                result = helper['eager_call'](model, *values, 2)
            torch.cuda.synchronize()
            result = result['action']
            if isinstance(result, torch.Tensor):
                result = result.detach().float().cpu().numpy()
            assert isinstance(result, np.ndarray), type(result)
            assert result.shape[-2:] == (32, 7) and np.isfinite(result).all()
            return {'actions': result}

    ready = dict(device=props.name, architecture=props.gcnArchName,
                 torch=torch.__version__, hip=torch.version.hip, visible_gpus=1,
                 denoising_steps=2, action_horizon=32, input_seed=1234,
                 inference_seed=42, precision='bfloat16', compile=False,
                 image_shape=[1, 3, 224, 448], text_context=[1, 128, 4096],
                 text_encoder=False, fixture='episode_perf.py build_inputs',
                 synthetic_input=True, checkpoint_load_clean=True, loaded_modules=loads, pid=os.getpid())
    (a.output / 'server-ready.json').write_text(json.dumps(ready, indent=2))
    from tools.websocket_policy_server import WebsocketPolicyServer
    WebsocketPolicyServer(Policy(), host='127.0.0.1', port=a.port, metadata=ready).serve_forever()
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
            with np.load(a.output / 'fixture.npz', allow_pickle=False) as data:
                payload = {key: data[key] for key in data.files}
            payload.update(type='infer', request_id='upstream-fixture')
            for _ in range(3):
                start = time.perf_counter()
                client.send(msgpack_numpy.packb(payload))
                response = msgpack_numpy.unpackb(client.recv(timeout=240))
                assert response['ok'], response
                action = np.asarray(response['data']['actions'])
                assert action.shape[-2:] == (32, 7) and np.isfinite(action).all()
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
record = dict(status='SERVING_SMOKE_PASS', model='fastwam', transport='WebSocket',
              server='Pinned DiT4DiT WebsocketPolicyServer',
              adapter='FastWAM infer_action, publisher episode_perf.py fixture',
              synthetic_input=True, requests=3, model_loaded_once=True,
              response_shapes=shapes, responses_finite=True,
              diagnostic_client_latency_s=latencies, runtime=ready,
              throughput_benchmark='NOT_RUN', task_success_evaluation='NOT_RUN',
              server_stopped=process.poll() is not None)
(a.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
