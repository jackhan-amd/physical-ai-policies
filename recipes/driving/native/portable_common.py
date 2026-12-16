import argparse,hashlib
from pathlib import Path
def paths():
    p=argparse.ArgumentParser()
    p.add_argument("--work-root",type=Path,required=True)
    p.add_argument("--models-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    a=p.parse_args()
    return a.work_root.resolve(),a.models_root.resolve(),a.data_root.resolve()
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()
