"""Inspect remaining model assets without downloading checkpoint payloads."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--catalog', type=Path, required=True)
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
os.environ.pop('HF_TOKEN', None)
os.environ['HF_HOME'] = str(args.models_root / 'huggingface')
os.environ.setdefault('HF_TOKEN_PATH', str(Path.home() / '.cache/huggingface/token'))
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

api = HfApi()
records = []
for model in json.loads(args.catalog.read_text())['models']:
    uri = model['checkpoint']['uri']
    if not uri or uri.startswith('gs://'):
        records.append(dict(model=model['id'], status='SOURCE_SPECIFIC_ACQUISITION', uri=uri))
        continue
    try:
        info = api.model_info(uri, revision=model['checkpoint'].get('revision'), files_metadata=True)
        files = [dict(file=f.rfilename, bytes=f.size) for f in info.siblings]
        weights = [f for f in files if f['file'].endswith(('.safetensors', '.pt', '.pth', '.ckpt', '.msgpack'))]
        candidates = weights or files
        selected = candidates[0]['file']
        get_hf_file_metadata(hf_hub_url(uri, selected, revision=info.sha), token=True)
        record = dict(model=model['id'], uri=uri, revision=info.sha, status='ACCESS_OK',
                      gated=info.gated, files=files)
    except Exception as error:
        response = getattr(error, 'response', None)
        record = dict(model=model['id'], uri=uri, status='ACCESS_BLOCKED',
                      error=type(error).__name__, http_status=getattr(response, 'status_code', None))
    records.append(record)
    print(json.dumps({k:v for k,v in record.items() if k != 'files'}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2))
args.output.write_text(json.dumps(records, indent=2))
