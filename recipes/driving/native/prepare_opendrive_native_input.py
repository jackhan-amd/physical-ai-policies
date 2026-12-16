import os,pathlib,json,pickle,hashlib,copy,random
import numpy as np,torch
from mmengine import Config
from transformers import AutoTokenizer
from portable_common import paths,sha256
R,M,D=paths()
source=R/"compat-sources/opendrivevla-torch25"
raw=D/"nuscenes-mini/data";assets=D/"opendrive-publisher-assets"
out=D/"prepared/opendrivevla/nuscenes-mini";out.mkdir(parents=True,exist_ok=True)
fixture=out/"fixture";nusc_fixture=fixture/"data/nuscenes";nusc_fixture.mkdir(parents=True,exist_ok=True)
for name in ["samples","sweeps","maps","v1.0-mini","can_bus"]:
 link=nusc_fixture/name
 if not link.exists():link.symlink_to(raw/name,target_is_directory=True)
mini_tokens={x["token"] for x in json.loads((raw/"v1.0-mini/sample.json").read_text())}
with (assets/"cached_nuscenes_info.pkl").open("rb") as f:cache=pickle.load(f)
cache={k:v for k,v in cache.items() if k in mini_tokens}
assert cache,"No publisher cache entries overlap real mini"
with (nusc_fixture/"cached_nuscenes_info.pkl").open("wb") as f:pickle.dump(cache,f)
with (assets/"nuscenes_infos_temporal_val.pkl").open("rb") as f:infos=pickle.load(f)
infos["infos"]=[x for x in infos["infos"] if x["token"] in mini_tokens and x["token"] in cache]
assert infos["infos"],"No real validation info matches mini/cache"
infos["metadata"]["version"]="v1.0-mini"
ann=out/"publisher-mini-val-infos.pkl"
with ann.open("wb") as f:pickle.dump(infos,f)
random.seed(42);np.random.seed(42);torch.manual_seed(42)
np.int=int;np.float=float;np.bool=bool
import projects.mmdet3d_plugin
from drivevla.data_utils.nuscenes_llava_dataset import LLaVANuScenesDataset
from drivevla.data_utils.nuscenes_llava_datacollector import DataCollatorForLLaVANuScenesDataset
from llava.train.train import DataArguments
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
cfg=Config.fromfile(str(source/"projects/configs/stage1_track_map/base_track_map.py"))
dcfg=copy.deepcopy(cfg.data.test)
dcfg.update(data_root=str(nusc_fixture),ann_file=str(ann),file_client_args=dict(backend="disk"))
for item in dcfg.pipeline:
 if item["type"]=="LoadMultiViewImageFromFilesInCeph":
  item["file_client_args"]=dict(backend="disk");item["img_root"]=str(nusc_fixture)
asset=json.loads((R/"artifacts/opendrivevla-checkpoint.json").read_text())
assert asset["revision"]=="5b219caae79ae65b7068fc9cf442220b75f07dff"
checkpoint=M/asset["checkpoint_relative"]
tokenizer=AutoTokenizer.from_pretrained(str(checkpoint),use_fast=False,local_files_only=True)
os.chdir(fixture)
dataset=LLaVANuScenesDataset(tokenizer,DataArguments(data_path=None,lazy_preprocess=True,frames_upbound=32),dcfg,device=torch.device("cpu"),llava_test_mode=True,use_uniad_pth=False)
can=NuScenesCanBus(dataroot=str(raw));selected=None
for idx,info in enumerate(dataset.data_infos):
 if idx<5:continue
 token=info["token"];entry=cache[token]
 required=["gt_ego_lcf_feat","gt_ego_his_trajs","gt_ego_his_diff","gt_ego_fut_trajs","gt_ego_fut_cmd"]
 if any(k not in entry or not np.isfinite(entry[k]).all() for k in required):continue
 scene=dataset.nusc.get("scene",dataset.nusc.get("sample",token)["scene_token"])
 try:poses=can.get_messages(scene["name"],"pose");steers=can.get_messages(scene["name"],"steeranglefeedback")
 except Exception:continue
 if not poses or not steers:continue
 if not np.asarray(info["can_bus"]).any():continue
 selected=(idx,info,scene,poses,steers);break
assert selected is not None,"No mini validation sample has real CAN/cache/history"
idx,info,scene,poses,steers=selected
sample=dataset[idx]
assert "does not have a conversation" not in sample["question"]
batch=DataCollatorForLLaVANuScenesDataset(tokenizer=tokenizer,llava_test_mode=True)([sample])
assert torch.isfinite(batch["input_ids"]).all()
target=out/"native-input.pt";torch.save(batch,target)
def shapes(value):
 if isinstance(value,(torch.Tensor,np.ndarray)):return {"shape":list(value.shape),"dtype":str(value.dtype)}
 if hasattr(value,"tensor"):return {"class":type(value).__name__,"tensor":shapes(value.tensor)}
 if isinstance(value,dict):return {k:shapes(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [shapes(v) for v in value]
 return type(value).__name__
receipt=dict(status="INPUT_PREPARED",scope="CPU native input only; GPU_NOT_RUN",model="opendrivevla",source_revision="10e8095bc618d508cb70cca37b6956ac4db6e9f3",sample_index=idx,sample_token=info["token"],scene=scene["name"],mini_info_samples=len(infos["infos"]),publisher_cache_mini_entries=len(cache),can_pose_messages=len(poses),can_steering_messages=len(steers),input_relative=str(target.relative_to(D)),input_sha256=sha256(target),fixture_working_directory=str(fixture),pipeline="Native released base_track_map.data.test -> LLaVANuScenesDataset -> DataCollatorForLLaVANuScenesDataset",question=sample["question"],shape=shapes(batch),compatibility=["NumPy removed-name aliases np.int=int,np.float=float,np.bool=bool","Local filesystem storage backend replacing provider Ceph path only","Publisher full validation info/cache filtered by real mini tokens; metadata version set to v1.0-mini"],quality_evaluation="NOT_RUN")
(R/"artifacts/opendrive-prepared-input.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
