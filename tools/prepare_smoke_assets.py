"""Download reviewed model snapshots into persistent storage, never scratch."""
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--access-record', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HOME'] = str(args.models_root / 'huggingface')
os.environ['HF_HUB_CACHE'] = str(args.models_root / 'huggingface/hub')
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ.setdefault('HF_TOKEN_PATH', str(Path.home() / '.cache/huggingface/token'))
from huggingface_hub import snapshot_download

def acquire(record):
    if record['status'] != 'CONFIG_ACCESS_OK':
        return record
    slug = {'lerobot/smolvla_base': 'smolvla', 'nvidia/Alpamayo2-Edge': 'alpamayo2-edge',
            'HuggingFaceTB/SmolVLM2-500M-Video-Instruct': 'smolvlm2'}[record['model']]
    target = args.models_root / 'checkpoints' / slug / record['revision']
    snapshot_download(record['model'], revision=record['revision'], local_dir=target, max_workers=4)
    config = target / 'config.json'
    weights = list(target.glob('*.safetensors'))
    assert config.is_file() and weights, 'A complete checkpoint is required'
    files = {}
    for path in weights + [config]:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while block := stream.read(16 * 1024 * 1024):
                digest.update(block)
        files[path.name] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
    return dict(model=record['model'], revision=record['revision'], status='SNAPSHOT_READY',
                checkpoint_relative=str(target.relative_to(args.models_root)), files=files)

records = json.loads(args.access_record.read_text())
results = [acquire(record) for record in records]
args.output.write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
