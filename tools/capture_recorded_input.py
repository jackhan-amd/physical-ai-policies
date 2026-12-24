"""Save a uint8 RGB frame from an existing native input tensor, without model execution."""
import argparse,hashlib,json,os
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--key',default='image_frames');p.add_argument('--frame',type=int,default=0);p.add_argument('--model',required=True);a=p.parse_args()
 os.environ.update(ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
 import torch,numpy as np
 from PIL import Image
 data=torch.load(a.input,map_location='cpu',weights_only=False);tensor=data[a.key]
 assert tensor.dtype==torch.uint8 and tensor.ndim>=3
 if tensor.shape[-3]==3:rgb=tensor.reshape(-1,*tensor.shape[-3:])[a.frame].permute(1,2,0).contiguous().numpy()
 else:assert tensor.shape[-1]==3;rgb=tensor.reshape(-1,*tensor.shape[-3:])[a.frame].contiguous().numpy()
 a.output.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(rgb).save(a.output)
 record={'model':a.model,'kind':'Recorded native inference input, not a predicted output','input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'tensor_key':a.key,'flattened_frame_index':a.frame,'shape':list(rgb.shape),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'model_rerun':False}
 a.output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
 print('CAPTURED',a.model,list(rgb.shape))
if __name__=='__main__':main()
