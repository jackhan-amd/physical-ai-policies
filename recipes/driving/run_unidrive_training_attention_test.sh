#!/usr/bin/env bash
set -euo pipefail
r="$1";m="$2";d="$3"
export LD_LIBRARY_PATH="$r/runtimes/unidrive-geos-3.11.4:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE BWD_MODE=split
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR="$r/cache/triton-unidrive-training" OMP_NUM_THREADS=8 MIOPEN_DISABLE_CACHE=1
"$r/envs/unidrive-training25/bin/python" - "$r" <<'PY'
import json,runpy,sys,torch
from pathlib import Path
r=Path(sys.argv[1]);assert torch.version.hip and torch.cuda.device_count()==1;p=torch.cuda.get_device_properties(0);assert 'Instinct' in p.name
ns=runpy.run_path(str(r/'sources/flash-attention-v2.8.3-training/tests/test_flash_attn_triton_amd.py'))
records=[]
for dim in [32,128]:
 for dropout in [0.0,0.17]:
  print('UPSTREAM_ATTENTION_CHECK',dim,dropout,flush=True)
  ns['test_flash_attn_varlen_qkvpacked'](seqlen=128,d=dim,dropout_p=dropout,causal=False,local=False,alibi=False,deterministic=False,dtype=torch.float16)
  records.append(dict(head_dim=dim,dropout_p=dropout,status='PASS'))
(r/'artifacts/unidrive-training-attention-unit.json').write_text(json.dumps(dict(status='UPSTREAM_ATTENTION_TEST_PASS',scope='Official FlashAttention varlen forward/backward numerical tests; no model training claim',device=p.name,torch=torch.__version__,cases=records),indent=2)+chr(10));print('UPSTREAM_ATTENTION_TEST_PASS',flush=True)
PY
