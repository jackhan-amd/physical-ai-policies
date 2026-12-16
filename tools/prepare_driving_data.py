"""Cache the publisher navigation example's decoded observations on the CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--data-root', type=Path, required=True)
args = parser.parse_args()
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HUB_CACHE'] = str(args.data_root / 'physical-ai-av/hub')
os.environ.setdefault('HF_TOKEN_PATH', str(Path.home() / '.cache/huggingface/token'))
from alpamayo2_edge.inference import load_clip_manifest
from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
import torch

clip = load_clip_manifest(args.work_root / 'sources/alpamayo2-edge/examples/nav_samples.json')
data = load_physical_aiavdataset(**clip)
dest = args.data_root / 'prepared/alpamayo2-edge'
dest.mkdir(parents=True, exist_ok=True)
path = dest / 'navigation-sample.pt'
torch.save(data, path)
record = dict(clip=clip, file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              source='Publisher nav_samples.json and native PhysicalAI-AV loader',
              provenance=data.get('provenance'),
              tensor_shapes={k: list(v.shape) for k, v in data.items() if isinstance(v, torch.Tensor)})
(dest / 'input.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
