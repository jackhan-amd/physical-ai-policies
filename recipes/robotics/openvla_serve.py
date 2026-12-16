"""Exercise the publisher OpenVLA REST handler with its documented client fixture."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--server', action='store_true')
parser.add_argument('--port', type=int)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
asset = json.loads((args.work_root / 'artifacts/openvla-checkpoint.json').read_text())
checkpoint = args.models_root / asset['checkpoint_relative']

if args.server:
    import torch
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
    torch.backends.cuda.preferred_blas_library('cublas')
    source = args.work_root / 'sources/openvla/vla-scripts/deploy.py'
    spec = importlib.util.spec_from_file_location('publisher_openvla_server', source)
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    # Keep the native HTTP handler and app. Construct its model explicitly so the
    # CUDA-only FlashAttention default and local statistics override are optional.
    server = upstream.OpenVLAServer.__new__(upstream.OpenVLAServer)
    server.openvla_path = str(checkpoint)
    server.attn_implementation = 'eager'
    server.device = torch.device('cuda:0')
    native_processor = upstream.AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True)

    class MaskAlignedProcessor:
        def __call__(self, *values, **options):
            batch = native_processor(*values, **options)
            # predict_action appends the training-time empty token but leaves the
            # attention mask unchanged. Append both here so its native guard skips
            # that branch; preserve the intended tokens for eager attention.
            ids = batch['input_ids']
            if not torch.all(ids[:, -1] == 29871):
                batch['input_ids'] = torch.cat((ids, ids.new_full((ids.shape[0], 1), 29871)), dim=1)
                mask = batch['attention_mask']
                batch['attention_mask'] = torch.cat((mask, mask.new_ones((mask.shape[0], 1))), dim=1)
            assert batch['input_ids'].shape == batch['attention_mask'].shape
            return batch

    server.processor = MaskAlignedProcessor()
    server.vla, loading = upstream.AutoModelForVision2Seq.from_pretrained(
        str(checkpoint), attn_implementation='eager', torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, trust_remote_code=True, output_loading_info=True)
    server.vla = server.vla.to(server.device).eval()
    assert all(p.device.type == 'cuda' for p in server.vla.parameters())
    assert not any(loading.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']), loading
    stats = server.vla.norm_stats
    norm_key = 'bridge_orig' if 'bridge_orig' in stats else next(iter(stats))
    ready = dict(device=props.name, architecture=props.gcnArchName, backend='rocm',
                 visible_gpus=1, torch=torch.__version__, hip=torch.version.hip,
                 pid=os.getpid(), model_revision=asset['revision'], unnorm_key=norm_key,
                 attention_backend='eager', checkpoint_load_clean=True,
                 compatibility='Append native empty token and its attention-mask entry together')
    (args.output / 'server-ready.json').write_text(json.dumps(ready, indent=2))
    server.run(host='127.0.0.1', port=args.port)
    raise SystemExit(0)

import numpy as np
import requests
import json_numpy
json_numpy.patch()
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
command = [sys.executable, __file__, '--server', '--port', str(port),
           '--work-root', str(args.work_root), '--models-root', str(args.models_root),
           '--output', str(args.output)]
log = (args.output / 'server.log').open('w')
process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
latencies = []
outputs = []
try:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        assert process.poll() is None, 'Native server exited; inspect server.log'
        try:
            if requests.get(f'http://127.0.0.1:{port}/openapi.json', timeout=1).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(1)
    else:
        raise TimeoutError('Server did not become ready')
    ready = json.loads((args.output / 'server-ready.json').read_text())
    # Exact synthetic image/instruction from the publisher deploy.py client demo.
    payload = dict(image=np.zeros((256, 256, 3), dtype=np.uint8), instruction='do something',
                   unnorm_key=ready['unnorm_key'])
    for _ in range(3):
        start = time.perf_counter()
        response = requests.post(f'http://127.0.0.1:{port}/act', json=payload, timeout=180)
        response.raise_for_status()
        action = np.asarray(response.json())
        assert action.shape == (7,) and np.isfinite(action).all(), response.text[:250]
        latencies.append(time.perf_counter() - start)
        outputs.append(action.tolist())
    assert process.poll() is None and ready['pid'] == process.pid
finally:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    log.close()
record = dict(status='SERVING_SMOKE_PASS', model='openvla', transport='HTTP',
              handler='Pinned upstream deploy.py OpenVLAServer.predict_action',
              fixture='Publisher deploy.py zero-image client example',
              synthetic_input=True, bind='127.0.0.1', requests=3,
              model_loaded_once=True, response_shape=[7], responses_finite=True,
              responses=outputs, diagnostic_client_latency_s=latencies,
              throughput_benchmark='NOT_RUN', task_success_evaluation='NOT_RUN',
              server_stopped=process.poll() is not None, runtime=ready)
(args.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
