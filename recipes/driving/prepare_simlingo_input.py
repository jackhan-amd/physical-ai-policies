"""Prepare one SimLingo driving input with its native dataset and collator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True)
p.add_argument('--models-root',type=Path,required=True)
p.add_argument('--data-root',type=Path,required=True)
a=p.parse_args()
source=a.work_root/'sources/simlingo'
sys.path.insert(0,str(source))
os.environ['HF_HOME']=str(a.models_root/'huggingface')
case=json.loads((a.work_root/'artifacts/simlingo-recorded-case.json').read_text())
asset=json.loads((a.work_root/'artifacts/simlingo-model-assets.json').read_text())
backbone=json.loads((a.work_root/'artifacts/internvl2-1b-model-assets.json').read_text())
root=a.data_root/case['case_relative']
stage=a.work_root/'fixtures/simlingo'
(stage/'data').mkdir(parents=True,exist_ok=True)
for name,target in [('simlingo',root/'data/simlingo'),
                    ('augmented_templates',source/'data/augmented_templates')]:
    link=stage/'data'/name
    if not link.exists():link.symlink_to(target,target_is_directory=True)
out=a.data_root/'prepared/simlingo'/case['revision']
out.mkdir(parents=True,exist_ok=True)
os.chdir(stage)
import hydra
from omegaconf import OmegaConf
import numpy as np
import torch
from transformers import AutoProcessor
from simlingo_training.dataloader.dataset_driving import Data_Driving
from simlingo_training.dataloader.datamodule import DataModule

@hydra.main(version_base=None,config_path=None,config_name=None)
def prepare(_):
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    cfg=OmegaConf.load(a.models_root/asset['storage_relative']/'simlingo/.hydra/config.yaml')
    base=OmegaConf.to_container(cfg.data_module.base_dataset,resolve=True)
    base.update(data_path='',bucket_path='',use_qa=False,use_commentary=False,
                img_augmentation=False,img_shift_augmentation=False,use_town13=False)
    processor=AutoProcessor.from_pretrained(str(a.models_root/backbone['storage_relative']),trust_remote_code=True)
    data=Data_Driving(**base,split='train',bucket_name='all')
    assert len(data)>0,'No complete driving observations in the selected publisher route'
    params=OmegaConf.to_container(cfg.data_module,resolve=True)
    params.pop('_target_',None);params.pop('base_dataset')
    params.update(encoder_variant='OpenGVLab/InternVL2-1B',batch_size=1,num_workers=0)
    module=DataModule(base_dataset=OmegaConf.create(base),processor=processor,**params)
    sample=data[0]
    batch=module.dl_collate_fn([sample])
    inputs=batch.driving_input
    # Online inference has no training answer. Keep only the collator's inference
    # prompt in both fields; DrivingModel.forward selects prompt_inference.
    inputs=inputs._replace(prompt=inputs.prompt_inference)
    torch.save(inputs,out/'input.pt')
    receipt=dict(status='INPUT_PREPARED',dataset='RenzKa/simlingo',revision=case['revision'],
                 selected_route=case['selected_log'],split='training',sample_index=0,
                 sample_count=len(data),measurement_frame=Path(sample.measurement_path).name,
                 seed=42,augmentation=False,qa=False,commentary=False,
                 preprocessing='Native Data_Driving and DataModule.dl_collate_fn',
                 input_relative=str((out/'input.pt').relative_to(a.data_root)),
                 input_sha256=hashlib.sha256((out/'input.pt').read_bytes()).hexdigest(),
                 camera_shape=list(inputs.camera_images.shape),
                 inference_prompt_only=True,quality_evaluation='NOT_RUN')
    (a.work_root/'artifacts/simlingo-prepared-input.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)

sys.argv=[__file__,'hydra.run.dir='+str(a.work_root/'artifacts/simlingo-input-hydra'),
          'hydra.output_subdir=null']
prepare()
