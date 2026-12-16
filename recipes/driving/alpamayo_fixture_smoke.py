"""Checkpoint inference with the unmodified upstream synthetic input fixture.

No PhysicalAI-AV data is accessed. The input is raw_sample() in the pinned
publisher tests/test_inputs.py. This is a GPU API contract check, not driving
quality evaluation or a representative performance workload.
"""
import argparse
import ast
import faulthandler
import hashlib
import json
from pathlib import Path

import torch
from alpamayo2_edge.checkpoint import load_model
from alpamayo2_edge.inference import _json_value, run_data

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--data-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
assert torch.version.hip and torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library('cublas')
faulthandler.enable()
faulthandler.dump_traceback_later(180, repeat=True)
fixture_file = args.work_root / 'sources/alpamayo2-edge/tests/test_inputs.py'
source = fixture_file.read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'raw_sample')
namespace = {'torch': torch}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(fixture_file), 'exec'), namespace)
data = namespace['raw_sample']()
prepared = args.data_root / 'prepared/alpamayo2-edge-upstream-fixture'
prepared.mkdir(parents=True, exist_ok=True)
torch.save(data, prepared / 'raw_sample.pt')
assets = json.loads((args.work_root / 'artifacts/checkpoints.json').read_text())
asset = next(x for x in assets if x['model'] == 'nvidia/Alpamayo2-Edge')
checkpoint = args.models_root / asset['checkpoint_relative']
print('LOADING_NATIVE_CHECKPOINT', flush=True)
model, loading = load_model(str(checkpoint), device='cuda', dtype='bfloat16',
                           attn_implementation='sdpa', local_files_only=True)
assert all(p.device.type == 'cuda' for p in model.parameters())
# Sampling values match the pinned publisher inference CLI defaults.
settings = dict(seed=43, top_p=0.98, top_k=None, temperature=0.6,
                num_traj_sets=1, num_traj_samples=1, max_generation_length=256,
                diffusion_kwargs={'inference_step': 10})
print('CHECKPOINT_LOADED_RUNNING_UPSTREAM_FIXTURE', flush=True)
native = run_data(model, data, 'upstream-raw-sample', args.output, settings, 'cuda')
assert native['finite'] and native['pred_xyz_shape'] == [1, 1, 1, 64, 3]
faulthandler.cancel_dump_traceback_later()
record = dict(status='SMOKE_PASS', workflow='inference',
              scope='Released checkpoint with unmodified upstream synthetic input fixture',
              device=props.name, architecture=props.gcnArchName, visible_gpus=1,
              backend='rocm', torch=torch.__version__, hip=torch.version.hip,
              model_revision=asset['revision'], dtype='bfloat16', attention_backend='sdpa',
              blas_preference=str(torch.backends.cuda.preferred_blas_library()),
              fixture='tests/test_inputs.py:raw_sample',
              fixture_file_sha256=hashlib.sha256(fixture_file.read_bytes()).hexdigest(),
              input_type='synthetic black frames and stationary pose history',
              input_shapes={k: list(v.shape) for k, v in data.items() if isinstance(v, torch.Tensor)},
              parameters=settings, loading_info=loading,
              predicted_xyz_shape=native['pred_xyz_shape'],
              predicted_rotation_shape=native['pred_rot_shape'], finite=True,
              real_driving_data_used=False, driving_quality_evaluation='NOT_RUN',
              representative_throughput_benchmark='NOT_RUN', fine_tuning='NOT_RUN')
(args.output / 'result.json').write_text(json.dumps(_json_value(record), indent=2))
print(json.dumps(_json_value(record), indent=2))
