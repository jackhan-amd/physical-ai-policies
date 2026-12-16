"""Acquire one complete model snapshot at an already resolved immutable revision."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--inventory', type=Path, required=True)
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--model', required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--include', action='append')
parser.add_argument('--hub-cache',action='store_true',help='Use the shared Hugging Face cache for native Hub loaders.')
args = parser.parse_args()
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HOME'] = str(args.models_root / 'huggingface')
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ.setdefault('HF_TOKEN_PATH', str(Path.home() / '.cache/huggingface/token'))
from huggingface_hub import snapshot_download

record = next(x for x in json.loads(args.inventory.read_text()) if x['model'] == args.model)
assert record['status'] == 'ACCESS_OK', record
target = args.models_root / 'checkpoints' / args.model / record['revision']
if args.hub_cache:
    target=Path(snapshot_download(record['uri'],revision=record['revision'],cache_dir=args.models_root/'huggingface/hub',allow_patterns=args.include,max_workers=3))
else:
    snapshot_download(record['uri'], revision=record['revision'], local_dir=target,
                      allow_patterns=args.include, max_workers=3)
result = dict(model=args.model, uri=record['uri'], revision=record['revision'],
              checkpoint_relative=str(target.relative_to(args.models_root)),
              status='SNAPSHOT_READY', include=args.include)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
