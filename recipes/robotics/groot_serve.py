"""Exercise the native GR00T ZMQ service with a provided synthetic observation."""
import argparse
import ast
import hashlib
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
p.add_argument('--output', type=Path, required=True)
p.add_argument('--server', action='store_true')
p.add_argument('--port', type=int)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
source = a.work_root / 'sources/groot'
sys.path.insert(0, str(source))
# The upstream CI suite intentionally skips checkpoint weights. Do not inherit
# that test configuration when exercising released, trained model parameters.
os.environ['GROOT_SKIP_HF_MODEL_WEIGHTS'] = '0'
os.environ.pop('PYTEST_CURRENT_TEST', None)
import numpy as np
from gr00t.policy.server_client import PolicyClient, PolicyServer, MsgSerializer

if a.server:
    import torch
    import transformers
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    torch.manual_seed(42)
    asset = json.loads((a.work_root / 'artifacts/groot-n1.7-checkpoint.json').read_text())
    checkpoint = a.models_root / asset['checkpoint_relative']
    original_loader = transformers.AutoModel.from_pretrained
    load_receipt = {}

    def checked_loader(*args, **kwargs):
        model, info = original_loader(*args, **kwargs, output_loading_info=True)
        assert not any(info.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']), info
        load_receipt['checkpoint_load_clean'] = True
        return model

    transformers.AutoModel.from_pretrained = checked_loader
    policy = Gr00tPolicy(embodiment_tag='OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT',
                         model_path=str(checkpoint), device='cuda:0', strict=True)
    assert load_receipt['checkpoint_load_clean']
    assert all(v.device.type == 'cuda' for v in policy.model.parameters())
    fixture_path = source / 'tests/gr00t/policy/test_gr00t_policy_gpu.py'
    tree = ast.parse(fixture_path.read_text())
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_build_observation')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(fixture_path), 'exec'), namespace)
    observation = namespace['_build_observation'](policy, batch_size=1, seed=42)
    (a.output / 'fixture.msgpack').write_bytes(MsgSerializer.to_bytes(observation))
    ready = dict(device=props.name, architecture=props.gcnArchName, visible_gpus=1,
                 torch=torch.__version__, hip=torch.version.hip,
                 transformers=transformers.__version__, model_revision=asset['revision'],
                 fixture='tests/gr00t/policy/test_gr00t_policy_gpu.py:_build_observation',
                 fixture_file_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
                 synthetic_input=True, fixture_seed=42, model_seed=42,
                 precision='bfloat16', strict=True, checkpoint_load_clean=True,
                 model_weights_skipped=False, effective_config=policy.model.config.to_dict(),
                 pid=os.getpid())
    (a.output / 'server-ready.json').write_text(json.dumps(ready, indent=2, default=str))
    with PolicyServer(policy, host='127.0.0.1', port=a.port) as server:
        server.run()
    raise SystemExit(0)

with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
cmd = [sys.executable, __file__, '--server', '--port', str(port), '--work-root', str(a.work_root),
       '--models-root', str(a.models_root), '--output', str(a.output)]
latencies, response_shapes = [], []
with (a.output / 'server.log').open('w') as log:
    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        with PolicyClient(host='127.0.0.1', port=port, timeout_ms=1000, strict=False) as client:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                assert process.poll() is None, 'Server exited; inspect server.log'
                if client.ping():
                    break
                time.sleep(1)
            else:
                raise TimeoutError('GR00T server did not become ready')
            ready = json.loads((a.output / 'server-ready.json').read_text())
            observation = MsgSerializer.from_bytes((a.output / 'fixture.msgpack').read_bytes())
            client.timeout_ms = 240000
            client._init_socket()
            for _ in range(3):
                start = time.perf_counter()
                action, info = client.get_action(observation)
                assert isinstance(action, dict) and action
                shapes = {}
                for key, value in action.items():
                    value = np.asarray(value)
                    assert value.ndim == 3 and value.shape[0] == 1 and np.isfinite(value).all()
                    shapes[key] = list(value.shape)
                response_shapes.append(shapes)
                latencies.append(time.perf_counter() - start)
            client.kill_server()
        process.wait(timeout=30)
        assert process.returncode == 0
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
record = dict(status='SERVING_SMOKE_PASS', model='groot-n1.7', transport='ZMQ',
              handler='Pinned PolicyServer with Gr00tPolicy.get_action',
              synthetic_input=True, requests=3, model_loaded_once=True,
              response_shapes=response_shapes, responses_finite=True, runtime=ready,
              diagnostic_client_latency_s=latencies, server_stopped=True,
              throughput_benchmark='NOT_RUN', task_success_evaluation='NOT_RUN')
(a.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
