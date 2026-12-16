"""Probe pinned model metadata and config access without downloading weights."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--catalog', type=Path)
parser.add_argument('models', nargs='+')
args = parser.parse_args()
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HOME'] = str(args.models_root / 'huggingface')
os.environ['HF_HUB_CACHE'] = str(args.models_root / 'huggingface/hub')
os.environ.setdefault('HF_TOKEN_PATH', str(Path.home() / '.cache/huggingface/token'))
from huggingface_hub import HfApi, hf_hub_download

records = []
pins = {}
if args.catalog:
    for model in json.loads(args.catalog.read_text())['models']:
        for entry in [model['checkpoint'], *model.get('checkpoint_dependencies', [])]:
            if entry.get('revision'):
                pins[entry['uri']] = entry['revision']
for name in args.models:
    try:
        info = HfApi().model_info(name, revision=pins.get(name))
        config = hf_hub_download(name, 'config.json', revision=info.sha)
        records.append(dict(model=name, revision=info.sha, status='CONFIG_ACCESS_OK',
                            gated=info.gated, config_bytes=Path(config).stat().st_size))
    except Exception as error:
        response = getattr(error, 'response', None)
        records.append(dict(model=name, status='BLOCKED', error=type(error).__name__,
                            http_status=getattr(response, 'status_code', None)))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2))
