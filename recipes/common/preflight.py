"""Validate the allocated HIP device; this is not a model smoke result."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--expected-gpu', default='Instinct')
args = parser.parse_args()
assert torch.version.hip and torch.cuda.is_available(), 'HIP GPU is required'
assert torch.cuda.device_count() == 1, 'Exactly one visible GPU is required'
props = torch.cuda.get_device_properties(0)
assert args.expected_gpu.upper() in props.name.upper(), props.name
assert 'gfx942' in props.gcnArchName, props.gcnArchName
inventory = subprocess.check_output(['rocminfo'], text=True)
assert 'gfx942' in inventory, 'rocminfo disagrees with the runtime architecture'
product = subprocess.check_output(['rocm-smi', '--showproductname', '--showuse'], text=True)
assert args.expected_gpu.upper() in inventory.upper(), 'rocminfo marketing name disagrees with runtime'
for dtype in [torch.float32, torch.bfloat16]:
    x = torch.ones((32, 32), dtype=dtype, device='cuda')
    y = x @ x
    torch.cuda.synchronize()
    assert torch.isfinite(y).all() and torch.all(y == 32)
result = dict(status='PREFLIGHT_PASS', scope='Device identity and bounded matrix checks only',
              device=props.name, architecture=props.gcnArchName, visible_gpus=1,
              torch=torch.__version__, hip=torch.version.hip,
              smi_product_label_matches=args.expected_gpu.upper() in product.upper(),
              total_memory_bytes=props.total_memory,
              visibility={k: os.environ.get(k) for k in
                          ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']})
args.output.mkdir(parents=True, exist_ok=True)
(args.output / 'preflight.json').write_text(json.dumps(result, indent=2))
(args.output / 'rocminfo.txt').write_text(inventory)
(args.output / 'gpu-products.txt').write_text(product)
print(json.dumps(result, indent=2))
