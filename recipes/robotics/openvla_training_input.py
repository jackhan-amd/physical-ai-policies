"""Validate the unchanged native LIBERO RLDS loader before GPU training."""
import argparse,hashlib,json,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import numpy as np,torch
np.random.seed(42);tf.random.set_seed(42);torch.manual_seed(42)
from transformers import AutoProcessor
from prismatic.vla.datasets import RLDSDataset,RLDSBatchTransform
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
checkpoint=json.loads((a.work_root/'artifacts/openvla-checkpoint.json').read_text())
data=json.loads((a.work_root/'artifacts/openvla-finetune-assets.json').read_text())
root=a.models_root/checkpoint['checkpoint_relative']
processor=AutoProcessor.from_pretrained(root,trust_remote_code=True)
config=json.loads((root/'config.json').read_text())
transform=RLDSBatchTransform(ActionTokenizer(processor.tokenizer),processor.tokenizer,processor.image_processor.apply_transform,PurePromptBuilder)
dataset=RLDSDataset(a.data_root/data['data_root_relative'],data['dataset_name'],transform,resize_resolution=tuple(config['image_sizes']),shuffle_buffer_size=32,image_aug=False)
sample=next(iter(dataset))
record=dict(status='NATIVE_INPUT_PREPARED',dataset_name=data['dataset_name'],dataset_revision=data['revision'],dataset_length=len(dataset),dataset_statistics=dataset.dataset_statistics,tensorflow=tf.__version__,tensorflow_gpu_devices=0,input={})
for key,value in sample.items():
 if isinstance(value,torch.Tensor):
  assert torch.isfinite(value).all()
  record['input'][key]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 else:record['input'][key]=str(value)
assert int((sample['labels']!=-100).sum())==8
(a.output/'input.json').write_text(json.dumps(record,indent=2,default=lambda x:x.tolist())+chr(10))
print(json.dumps(record['input']),flush=True);print('NATIVE_INPUT_PREPARED',flush=True)
