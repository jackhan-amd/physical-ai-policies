"""Run the pinned publisher navigation CLI on one Instinct and verify its output."""
import argparse
import json
import hashlib
from pathlib import Path
import runpy
import sys

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--data-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
assert torch.version.hip and torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
assets = json.loads((args.work_root / 'artifacts/checkpoints.json').read_text())
asset = next(x for x in assets if x['model'] == 'nvidia/Alpamayo2-Edge')
checkpoint = args.models_root / asset['checkpoint_relative']
prepared = args.data_root / 'prepared/alpamayo2-edge'
input_record = json.loads((prepared / 'input.json').read_text())
input_file = prepared / input_record['file']
assert hashlib.sha256(input_file.read_bytes()).hexdigest() == input_record['sha256']
import importlib
data_loader = importlib.import_module('alpamayo2_edge.load_physical_aiavdataset')

def cached_input(**clip):
    assert clip == input_record['clip']
    return torch.load(input_file, map_location='cpu', weights_only=False)

data_loader.load_physical_aiavdataset = cached_input
sys.argv = ['alpamayo2_edge.inference', '--model-id', str(checkpoint),
            '--manifest', str(args.work_root / 'sources/alpamayo2-edge/examples/nav_samples.json'),
            '--output', str(args.output), '--device', 'cuda', '--dtype', 'bfloat16',
            '--attn-implementation', 'sdpa', '--num-traj-sets', '1', '--num-traj-samples', '1',
            '--seed', '23', '--local-files-only']
runpy.run_module('alpamayo2_edge.inference', run_name='__main__')
native = json.loads((args.output / 'report.json').read_text())
sample = native['samples'][0]
assert sample['finite'] and sample['pred_xyz_shape'] == [1, 1, 1, 64, 3]
assert native['device'] == props.name
record = dict(status='SMOKE_PASS', model='alpamayo-2-edge',
              workflow='inference', device=props.name, architecture=props.gcnArchName,
              backend='rocm', visible_gpus=1, torch=torch.__version__, hip=torch.version.hip,
              model_revision=asset['revision'], attention_backend=native['attention_backend'],
              parameters=native['settings'], predicted_xyz_shape=sample['pred_xyz_shape'],
              predicted_rotation_shape=sample['pred_rot_shape'], finite=True,
              input_source=sample.get('input_source'), quality_evaluation='NOT_RUN',
              prepared_input_sha256=input_record['sha256'],
              fine_tuning='NOT_RUN')
(args.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
