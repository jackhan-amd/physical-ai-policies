"""Acquire the publisher DROID fine-tuning demo using its Git/LFS content pins."""
import argparse,hashlib,json,re,shutil,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);a=p.parse_args()
commit='83485ee431d67abd90f3d7032e917df368bef05f';source=a.work_root/'sources/groot/demo_data/droid_sample'
target=a.data_root/'groot-droid-demo'/commit;target.mkdir(parents=True,exist_ok=True);records=[]
for file in sorted(source.rglob('*')):
 if not file.is_file():continue
 relative=file.relative_to(source);dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True)
 raw=file.read_bytes();uri=None
 if raw.startswith(b'version https://git-lfs.github.com/spec/v1'):
  pointer=raw.decode();expected=re.search(r'oid sha256:([0-9a-f]{64})',pointer).group(1);size=int(re.search(r'^size (\d+)',pointer,re.M).group(1))
  uri=f'https://media.githubusercontent.com/media/NVIDIA/Isaac-GR00T/{commit}/demo_data/droid_sample/{relative.as_posix()}'
  if not dest.exists():
   partial=dest.with_suffix(dest.suffix+'.partial')
   with urllib.request.urlopen(uri,timeout=120) as response,partial.open('wb') as stream:
    while block:=response.read(8*1024*1024):stream.write(block)
   assert partial.stat().st_size==size
   assert hashlib.file_digest(partial.open('rb'),'sha256').hexdigest()==expected
   partial.replace(dest)
 else:
  expected=hashlib.sha256(raw).hexdigest();size=len(raw)
  if not dest.exists():shutil.copyfile(file,dest)
 actual=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest();assert actual==expected
 records.append(dict(file=str(relative),bytes=size,sha256=actual,uri=uri))
result=dict(status='DATA_READY',dataset='Publisher demo_data/droid_sample',source_commit=commit,dataset_relative=str(target.relative_to(a.data_root)),files=records)
(a.work_root/'artifacts/groot-finetune-assets.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(status=result['status'],files=len(records),bytes=sum(x['bytes'] for x in records))),flush=True)
