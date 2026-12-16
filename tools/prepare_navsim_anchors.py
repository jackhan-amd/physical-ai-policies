"""Acquire the unchanged publisher DiffusionDrive trajectory anchors."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True);p.add_argument('--models-root',type=Path,required=True)
a=p.parse_args()
url='https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy'
expected='2d341e525d7882ee5e916c67d37bea571e4c793cf801f0fff3eff59d38b20d98'
relative=Path('auxiliary/diffusiondrive/kmeans_navsim_traj_20.npy');target=a.models_root/relative;target.parent.mkdir(parents=True,exist_ok=True)
if not target.exists():urllib.request.urlretrieve(url,target)
assert hashlib.sha256(target.read_bytes()).hexdigest()==expected,'Trajectory anchor checksum mismatch'
record=dict(uri=url,sha256=expected,storage_relative=relative.as_posix())
(a.work_root/'artifacts/diffusiondrive-anchors.json').write_text(json.dumps(record,indent=2)+chr(10));print('ANCHORS_VERIFIED',flush=True)
