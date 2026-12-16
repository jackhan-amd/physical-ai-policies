"""Compare trusted prepared nuScenes inputs without weakening model-tensor checks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch

GEOMETRY = {
 'unidrivevla': {r'root.img_metas.DataContainer[0][0].T_global_inv'},
 'opendrivevla': {r'root.uniad_data.img_metas[0][0].lidar2img[4]',r'root.uniad_data.img_metas[0][0].lidar2img[5]'},
}

def compare(reference,candidate,model):
 errors=[];rounding=[];counts={'exact_tensors':0,'exact_arrays':0}
 def walk(x,y,path):
  if type(x) is not type(y):errors.append({'path':path,'reason':'type'});return
  if type(x).__name__=='DataContainer':
   for key in ['stack','cpu_only','padding_value','pad_dims']:walk(getattr(x,key),getattr(y,key),path+'.'+key)
   walk(x.data,y.data,path+'.DataContainer');return
  if isinstance(x,torch.Tensor):
   if x.dtype!=y.dtype or x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all() or not torch.equal(x,y):errors.append({'path':path,'reason':'tensor_not_exact_or_nonfinite'})
   else:counts['exact_tensors']+=1
  elif isinstance(x,np.ndarray):
   if x.dtype!=y.dtype or x.shape!=y.shape:errors.append({'path':path,'reason':'array_shape_or_dtype'});return
   if np.issubdtype(x.dtype,np.number) and (not np.isfinite(x).all() or not np.isfinite(y).all()):errors.append({'path':path,'reason':'nonfinite_array'});return
   if np.array_equal(x,y):counts['exact_arrays']+=1
   elif path in GEOMETRY[model] and x.dtype==np.float64 and x.shape==(4,4) and np.allclose(x,y,rtol=0,atol=1e-12):rounding.append({'path':path,'max_abs':float(np.max(np.abs(x-y))),'atol':1e-12,'rtol':0})
   else:errors.append({'path':path,'reason':'array_not_exact'})
  elif isinstance(x,dict):
   if x.keys()!=y.keys():errors.append({'path':path,'reason':'dict_keys'});return
   for k in x:walk(x[k],y[k],path+'.'+str(k))
  elif isinstance(x,(tuple,list)):
   if len(x)!=len(y):errors.append({'path':path,'reason':'sequence_length'});return
   for i,(xx,yy) in enumerate(zip(x,y,strict=True)):walk(xx,yy,f'{path}[{i}]')
  elif hasattr(x,'tensor'):
   if x.__dict__.keys()!=y.__dict__.keys():errors.append({'path':path,'reason':'object_keys'});return
   for k in x.__dict__:walk(vars(x)[k],vars(y)[k],path+'.'+k)
  elif isinstance(x,(float,np.floating)) and (not np.isfinite(x) or not np.isfinite(y)):errors.append({'path':path,'reason':'nonfinite_scalar'})
  elif x!=y:errors.append({'path':path,'reason':'value'})
 walk(reference,candidate,'root')
 return {'status':'INPUT_REPLAY_PASS' if not errors else 'INPUT_REPLAY_FAIL','model':model,**counts,'geometry_rounding':rounding,'errors':errors}

def main():
 p=argparse.ArgumentParser(description='Load only trusted local pickle-based inputs in the matching model environment.')
 p.add_argument('--model',choices=list(GEOMETRY),required=True)
 p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();result=compare(torch.load(a.reference,map_location='cpu',weights_only=False),torch.load(a.candidate,map_location='cpu',weights_only=False),a.model)
 for key,path in [('reference_sha256',a.reference),('candidate_sha256',a.candidate)]:
  digest=hashlib.sha256()
  with path.open('rb') as stream:
   while block:=stream.read(8*1024*1024):digest.update(block)
  result[key]=digest.hexdigest()
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 raise SystemExit(0 if result['status']=='INPUT_REPLAY_PASS' else 1)

if __name__=='__main__':main()
