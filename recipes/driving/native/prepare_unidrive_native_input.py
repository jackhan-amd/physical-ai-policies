import os,sys,pathlib,json,hashlib,subprocess,copy,random
import numpy as np,torch,mmcv
from portable_common import paths,sha256
R,M,D=paths()
source=R/"compat-sources/unidrivevla-torch25/nuScenes"
root=D/"nuscenes-mini/data";out=D/"prepared/unidrivevla/nuscenes-mini"
infos=out/"infos";infos.mkdir(parents=True,exist_ok=True)
os.chdir(source)
random.seed(42);np.random.seed(42);torch.manual_seed(42)
# Restore only NumPy's removed integer spelling, preserving its original Python-int semantics.
np.int=int
for filename,prefix in [("nuscenes_converter.py","nuscenes"),("vad_nuscenes_converter.py","vad_nuscenes")]:
 target=(infos/"mini"/(prefix+"_infos_train.pkl") if prefix=="nuscenes" else infos/(prefix+"_infos_temporal_train.pkl"))
 if not target.exists():
  subprocess.run([sys.executable,str(source/"tools/data_converter"/filename),"nuscenes","--root-path",str(root),"--canbus",str(root),"--out-dir",str(infos),"--extra-tag",prefix,"--version","v1.0-mini"],check=True)
import projects.mmdet3d_plugin
from mmdet.datasets import build_dataset
from mmcv.parallel import collate
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
cfg=mmcv.Config.fromfile(str(R/"artifacts/unidrive-input/checkpoint-config.py"))
dataset_cfg=copy.deepcopy(cfg.data.test)
dataset_cfg.update(data_root=str(root),version="v1.0-mini",ann_file=str(infos/"mini/nuscenes_infos_train.pkl"),vad_ann_file=str(infos/"vad_nuscenes_infos_temporal_train.pkl"),test_mode=True)
dataset=build_dataset(dataset_cfg)
can=NuScenesCanBus(dataroot=str(root))
selected=None
for index,info in enumerate(dataset.data_infos):
 scene=dataset.nusc.get("scene",info["scene_token"])
 if index<5 or not np.asarray(info["gt_ego_fut_masks"]).all():continue
 if info["token"] not in (dataset.vad_infos_map or {}):continue
 history=dataset.vad_infos_map[info["token"]].get("gt_ego_his_trajs")
 if history is None or not np.isfinite(history).all():continue
 try:
  poses=can.get_messages(scene["name"],"pose")
  steers=can.get_messages(scene["name"],"steeranglefeedback")
 except Exception:continue
 if not poses or not steers:continue
 if not np.isfinite(info["ego_status"]).all() or not np.any(info["ego_status"]):continue
 selected=(index,info,scene,poses,steers);break
assert selected is not None,"No real sample with CAN, VAD history and complete future observations"
index,info,scene,poses,steers=selected
sample=dataset[index]
assert sample["hist_traj"] is not None
batch=collate([sample],samples_per_gpu=1)
target=out/"native-test-input.pt"
torch.save(batch,target)
def shapes(value):
 if hasattr(value,"data") and value.__class__.__name__=="DataContainer":return {"DataContainer":shapes(value.data),"cpu_only":value.cpu_only}
 if isinstance(value,(torch.Tensor,np.ndarray)):return {"shape":list(value.shape),"dtype":str(value.dtype)}
 if isinstance(value,dict):return {k:shapes(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [shapes(v) for v in value]
 return type(value).__name__
receipt=dict(status="INPUT_PREPARED",scope="CPU native input preparation; GPU execution NOT_RUN",dataset="nuScenes v1.0-mini",sample_index=index,sample_token=info["token"],scene=scene["name"],timestamp=info["timestamp"],input_relative=str(target.relative_to(D)),input_sha256=sha256(target),native_pipeline=dataset_cfg["pipeline"],can_pose_messages=len(poses),can_steering_messages=len(steers),ego_status=info["ego_status"].tolist(),vad_history_present=True,numpy_compatibility="np.int=int removed-name alias only",fixture_contents=shapes(batch),source_hashes={name:sha256(source/"tools/data_converter"/name) for name in ["nuscenes_converter.py","vad_nuscenes_converter.py"]},quality_evaluation="NOT_RUN")
(R/"artifacts/unidrive-prepared-input.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
