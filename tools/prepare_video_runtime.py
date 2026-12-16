"""Expose the existing pinned PyAV FFmpeg runtime to native TorchCodec."""
import argparse,hashlib,importlib.metadata,importlib.util,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True);p.add_argument('--runtime-name',default='groot-video-libs');a=p.parse_args()
assert a.runtime_name and Path(a.runtime_name).name==a.runtime_name and a.runtime_name not in ['.','..']
root=Path(importlib.util.find_spec('av').origin).parent.parent/'av.libs';assert root.is_dir(),root
out=a.work_root/'runtimes'/a.runtime_name;out.mkdir(parents=True,exist_ok=True);files=[]
for source in sorted(root.iterdir()):
 if not source.is_file():continue
 names=[source.name]
 if '.so.' in source.name and source.name.startswith(('libav','libsw')):
  base,version=source.name.split('.so.',1);base=base.split('-')[0]
  names.extend([base+'.so.'+version.split('.')[0],base+'.so'])
 for name in names:
  dest=out/name
  if not dest.exists():dest.symlink_to(source.resolve())
  assert dest.resolve()==source.resolve()
 files.append(dict(file=source.name,bytes=source.stat().st_size,sha256=hashlib.file_digest(source.open('rb'),'sha256').hexdigest()))
assert any(x['file'].startswith('libavcodec') for x in files)
receipt=dict(av=importlib.metadata.version('av'),torchcodec=importlib.metadata.version('torchcodec'),scope='CPU video decoding only; model forward/backward stays on ROCm GPU',files=files)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(dict(status='VIDEO_RUNTIME_LINKED',av=receipt['av'],torchcodec=receipt['torchcodec'],libraries=len(files))))
