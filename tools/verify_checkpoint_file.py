"""Verify cached checkpoint bytes against immutable Hugging Face LFS digests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--inventory',type=Path,required=True)
p.add_argument('--model',required=True)
p.add_argument('--file',required=True)
p.add_argument('--path',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
os.environ.pop('HF_TOKEN',None)
from huggingface_hub import HfApi
record=next(x for x in json.loads(a.inventory.read_text()) if x['model']==a.model)
info=HfApi().model_info(record['uri'],revision=record['revision'],files_metadata=True)
blob=next(x for x in info.siblings if x.rfilename==a.file)
assert blob.lfs and blob.lfs.sha256, 'No publisher LFS SHA256 available'
with a.path.open('rb') as stream:
    digest=hashlib.file_digest(stream,'sha256').hexdigest()
assert digest==blob.lfs.sha256, 'Cached bytes do not match pinned publisher checkpoint'
result=dict(model=a.model,uri=info.id,revision=info.sha,file=a.file,sha256=digest,
            bytes=a.path.stat().st_size,status='CHECKPOINT_VERIFIED')
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
