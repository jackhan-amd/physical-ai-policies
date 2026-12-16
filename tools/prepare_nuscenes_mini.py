"""Acquire the official public nuScenes mini archive at a pinned ETag."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
a=p.parse_args()
url='https://www.nuscenes.org/data/v1.0-mini.tgz'
etag='"0e429041111a03d43ec0419e1eb02d5f-497"'
size=4167696325
root=a.data_root/'nuscenes-mini'
root.mkdir(parents=True,exist_ok=True)
archive=root/'v1.0-mini.tgz'
digest=hashlib.sha256()
if not archive.is_file() or archive.stat().st_size!=size:
    partial=archive.with_suffix('.partial')
    request=urllib.request.Request(url,headers={'If-Match':etag})
    with urllib.request.urlopen(request,timeout=120) as response,partial.open('wb') as stream:
        assert 'text/html' not in response.headers.get('Content-Type','')
        assert response.headers.get('ETag')==etag
        while block:=response.read(8*1024*1024):
            stream.write(block);digest.update(block)
    assert partial.stat().st_size==size
    partial.replace(archive)
else:
    with archive.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256')
target=root/'data'
marker=root/'extracted.json'
if not marker.exists():
    target.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as source:source.extractall(target,filter='data')
    marker.write_text(json.dumps({'archive_sha256':digest.hexdigest(),'status':'EXTRACTED'}))
assert (target/'v1.0-mini/scene.json').is_file()
receipt=dict(dataset='nuScenes mini',uri=url,etag=etag,bytes=size,sha256=digest.hexdigest(),
             storage_relative=str(target.relative_to(a.data_root)),status='DATA_READY',
             can_bus_expansion='NOT_ACQUIRED',map_expansion='NOT_ACQUIRED')
(a.work_root/'artifacts/nuscenes-mini-assets.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
