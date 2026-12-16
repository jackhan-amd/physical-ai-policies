"""Acquire the map archive named by the pinned NAVSIM publisher recipe."""
import argparse,hashlib,json,urllib.request,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
a=p.parse_args();root=a.data_root/'nuplan-maps/v1.1';root.mkdir(parents=True,exist_ok=True)
url='https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip'
archive=root/'nuplan-maps-v1.1.zip'
with urllib.request.urlopen(urllib.request.Request(url,method='HEAD')) as response:expected=int(response.headers['Content-Length']);etag=response.headers.get('ETag')
if not archive.exists() or archive.stat().st_size!=expected:
 partial=archive.with_suffix('.zip.partial');urllib.request.urlretrieve(url,partial);assert partial.stat().st_size==expected;partial.replace(archive)
with archive.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
assert sha=='444860429f9a3bcf89a6459d683fa82eb9219aa259d8d9b8cdefdb37f0b56b05','Map archive checksum mismatch'
with zipfile.ZipFile(archive) as bundle:
 for member in bundle.infolist():
  target=(root/member.filename).resolve();assert target.is_relative_to(root.resolve()),member.filename
 bundle.extractall(root)
 members=bundle.namelist()
record=dict(status='MAP_ASSETS_READY',url=url,bytes=expected,sha256=sha,etag=etag,root_relative=root.relative_to(a.data_root).as_posix(),top_level=sorted({x.split('/')[0] for x in members}),members=len(members))
(a.work_root/'artifacts/navsim-maps.json').write_text(json.dumps(record,indent=2)+chr(10));print(json.dumps(record),flush=True)
