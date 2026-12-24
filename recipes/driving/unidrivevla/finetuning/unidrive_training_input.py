import argparse,copy,hashlib,json,os,random,sys
from pathlib import Path
p=argparse.ArgumentParser()
for n in ['work-root','models-root','data-root']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();r,m,d=a.work_root,a.models_root,a.data_root
source=r/'compat-sources/unidrivevla-torch25/nuScenes';sys.path.insert(0,str(source));npz=json.loads((r/'artifacts/occ3d-mirror-acquisition.json').read_text());gts=Path(npz['extracted_root'])/'gts';root=d/'nuscenes-mini/data';link=root/'gts'
if not link.exists():link.symlink_to(gts,target_is_directory=True)
assert link.resolve()==gts.resolve()
fixture=r/'fixtures/unidrive-training';(fixture/'data').mkdir(parents=True,exist_ok=True)
link=fixture/'data/nuscenes'
if not link.exists():link.symlink_to(root,target_is_directory=True)
assert link.resolve()==root.resolve();os.chdir(fixture)
import numpy as np,torch,mmcv
np.int=int
random.seed(42);np.random.seed(42);torch.manual_seed(42)
import projects.mmdet3d_plugin
from mmdet.datasets import build_dataset
from mmcv.parallel import collate,DataContainer
cfg=mmcv.Config.fromfile(str(r/'artifacts/unidrive-input/checkpoint-config.py'));dc=copy.deepcopy(cfg.data.train);infos=d/'prepared/unidrivevla/nuscenes-mini/infos'
dc.update(data_root=str(root),version='v1.0-mini',ann_file=str(infos/'mini/nuscenes_infos_train.pkl'),vad_ann_file=str(infos/'vad_nuscenes_infos_temporal_train.pkl'),test_mode=False,work_dir=str(fixture))
from unidrive_selected_scene import SelectedNativeScene
base_dataset=build_dataset(dc);index=5;info=base_dataset.data_infos[index];dataset=SelectedNativeScene(base_dataset,index);sample=dataset[0];assert sample is not None
# Exercise the same native sequence-aware sampler used by the GPU runner.
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
loader=build_dataloader(dataset,samples_per_gpu=1,workers_per_gpu=0,num_gpus=1,dist=False,seed=42,runner_type='IterBasedRunner')
iterator=iter(loader)
for _ in range(3):assert next(iterator)['gt_occ_dense'] is not None
print('NATIVE_SEQUENCE_SAMPLER_THREE_BATCHES_PASS',flush=True)
for k in ['gt_occ_dense','hist_traj','gt_ego_fut_trajs','gt_ego_fut_masks','gt_bboxes_3d','gt_map_pts','gt_depth']:assert k in sample and sample[k] is not None,k
batch=collate([sample],samples_per_gpu=1)
def desc(x):
 if isinstance(x,DataContainer):return dict(container=True,cpu_only=x.cpu_only,data=desc(x.data))
 if isinstance(x,(torch.Tensor,np.ndarray)):
  t=torch.as_tensor(x)
  if t.is_floating_point():assert torch.isfinite(t).all()
  return dict(shape=list(t.shape),dtype=str(t.dtype))
 if isinstance(x,dict):return {k:desc(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [desc(v) for v in x]
 if hasattr(x,'tensor'):return dict(type=type(x).__name__,tensor=desc(x.tensor))
 return str(type(x))
out=d/'prepared/unidrivevla-training/nuscenes-mini';out.mkdir(parents=True,exist_ok=True);target=out/'native-train-input.pt';torch.save(batch,target)
record=dict(status='NATIVE_TRAINING_INPUT_PREPARED',dataset='nuScenes v1.0-mini with community-mirrored Occ3D labels',sample_index=index,sample_token=info['token'],dataset_config=dc.to_dict(),fixture_relative=str(target.relative_to(d)),fixture_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),batch=desc(batch),occupancy_provenance=npz,required_labels_complete=True)
(r/'artifacts/unidrive-training-input.json').write_text(json.dumps(record,indent=2,default=str)+chr(10));print('NATIVE_TRAINING_INPUT_PREPARED',record['sample_token'],json.dumps(record['batch']),flush=True)
