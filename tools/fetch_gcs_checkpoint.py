"""Fetch a public GCS checkpoint, pinning object generations and MD5 or CRC32C digests."""
import argparse
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

p = argparse.ArgumentParser()
p.add_argument('--bucket', required=True)
p.add_argument('--prefix', required=True)
p.add_argument('--model', required=True)
p.add_argument('--models-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
prefix = a.prefix.strip('/') + '/'
endpoint = 'https://storage.googleapis.com/storage/v1/b/' + urllib.parse.quote(a.bucket, safe='') + '/o'
items = []
page = None
while True:
    params = {'prefix': prefix}
    if page:
        params['pageToken'] = page
    with urllib.request.urlopen(endpoint + '?' + urllib.parse.urlencode(params), timeout=90) as response:
        data = json.load(response)
    items.extend(data.get('items', []))
    page = data.get('nextPageToken')
    if not page:
        break
assert items, 'No objects returned'
manifest = [{k: item.get(k) for k in ['name', 'generation', 'size', 'md5Hash', 'crc32c']} for item in items]
manifest.sort(key=lambda x: x['name'])
identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
target = a.models_root / 'checkpoints' / a.model / identity

def fetch(item):
    relative = Path(item['name'][len(prefix):])
    assert not relative.is_absolute() and '..' not in relative.parts
    destination = target / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = item['md5Hash'] or item['crc32c']
    assert expected is not None, 'No content checksum provided'

    def checksum():
        if item['md5Hash']:
            return hashlib.md5()
        import google_crc32c
        return google_crc32c.Checksum()
    if destination.is_file() and destination.stat().st_size == int(item['size']):
        digest_state = checksum()
        with destination.open('rb') as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest_state.update(block)
        digest = base64.b64encode(digest_state.digest()).decode()
        if digest == expected:
            return
    url = endpoint + '/' + urllib.parse.quote(item['name'], safe='') + '?' + urllib.parse.urlencode(
        {'alt': 'media', 'generation': item['generation']})
    partial = destination.with_name(destination.name + '.partial')
    digest = checksum()
    with urllib.request.urlopen(url, timeout=180) as response, partial.open('wb') as stream:
        while block := response.read(8 * 1024 * 1024):
            stream.write(block)
            digest.update(block)
    assert partial.stat().st_size == int(item['size']), item['name']
    assert base64.b64encode(digest.digest()).decode() == expected, item['name']
    partial.replace(destination)
    print(json.dumps({'object': item['name'], 'status': 'VERIFIED'}), flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(fetch, manifest))
(target / 'source-manifest.json').write_text(json.dumps(manifest, indent=2))
record = dict(model=a.model, uri=f'gs://{a.bucket}/{prefix}', revision_sha256=identity,
              checkpoint_relative=str(target.relative_to(a.models_root)),
              status='SNAPSHOT_READY', object_count=len(items), generation_pinned=True,
              content_checksums_verified=True)
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
