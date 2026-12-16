"""Verify actual gated weight/data file access without printing credentials."""
import argparse,json,os
from pathlib import Path
os.environ.pop('HF_TOKEN',None)
p=argparse.ArgumentParser();p.add_argument('--models-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
os.environ['HF_HOME']=str(a.models_root/'huggingface')
os.environ['HF_TOKEN_PATH']=str(Path.home()/'.cache/huggingface/token')
from huggingface_hub import HfApi,hf_hub_url,get_hf_file_metadata
api=HfApi();records=[]
for ident,uri,kind in [('groot-backbone','nvidia/Cosmos-Reason2-2B','model'),('alpamayo15-backbone','nvidia/Cosmos-Reason2-8B','model'),('opendrivevla','OpenDriveVLA/OpenDriveVLA-0.5B','model'),('physicalai-av','nvidia/PhysicalAI-Autonomous-Vehicles','dataset')]:
 try:
  info=api.repo_info(uri,repo_type=kind,files_metadata=True)
  files=[dict(file=f.rfilename,bytes=f.size) for f in info.siblings]
  candidates=[f for f in files if f['file'].endswith(('.safetensors','.bin','.pt'))] if kind=='model' else [f for f in files if f['file'].endswith(('.zip','.parquet','.tar'))]
  assert candidates
  probe=candidates[0]['file'];get_hf_file_metadata(hf_hub_url(uri,probe,repo_type=kind,revision=info.sha),token=True)
  record=dict(model=ident,uri=uri,repo_type=kind,revision=info.sha,status='ACCESS_OK',probe=probe,files=files)
 except Exception as error:
  record=dict(model=ident,uri=uri,repo_type=kind,status='ACCESS_BLOCKED',error=type(error).__name__,http_status=getattr(getattr(error,'response',None),'status_code',None))
 records.append(record);print(json.dumps({k:v for k,v in record.items() if k!='files'}),flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(records,indent=2))
