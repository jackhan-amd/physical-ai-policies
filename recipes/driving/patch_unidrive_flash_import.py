import argparse,hashlib,importlib.metadata,json,sysconfig
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work-root',type=Path,required=True);a=p.parse_args()
assert importlib.metadata.version('flash_attn')=='2.8.3'
p=Path(sysconfig.get_path('purelib'))/'flash_attn/flash_attn_triton_amd/interface_fa.py';s=p.read_text();old='from .bwd_prefill_onekernel import attention_prefill_backward_triton_split_oneKernel_impl';target='        elif BWD_MODE == "jingning":'+chr(10)
if old+chr(10) in s and not ('            '+old) in s:
 before=hashlib.sha256(p.read_bytes()).hexdigest();assert s.count(old)==1 and s.count(target)==1
 s=s.replace(old+chr(10),'').replace(target,target+'            '+old+chr(10));p.write_text(s)
 record=dict(path=str(p),before_sha256=before,after_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scope='Lazy import optional jingning one-kernel backward implementation; split forward/backward kernels unchanged')
 (a.work_root/'artifacts/unidrive-flash-lazy-import-patch.json').write_text(json.dumps(record,indent=2)+chr(10));print(json.dumps(record),flush=True)
else:assert ('            '+old) in s
