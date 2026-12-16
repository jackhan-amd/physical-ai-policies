"""Build native training features and genuine future/map targets from one log."""
import argparse,hashlib,json,os,pickle,sys
from pathlib import Path
p=argparse.ArgumentParser()
for name in ['work-root','models-root','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
os.environ['NUPLAN_MAPS_ROOT']=str(a.data_root/'nuplan-maps/v1.1/nuplan-maps-v1.0')
sys.path.insert(0,str(a.work_root/'sources/diffusiondrive'))
import torch,numpy as np
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder,TransfuserTargetBuilder
from navsim.common.dataclasses import Scene,SensorConfig
from navsim.planning.training.dataset import dump_feature_target_to_pickle,CacheOnlyDataset
case=json.loads((a.work_root/'artifacts/openscene-mini-recorded-case.json').read_text())
root=a.data_root/case['case_relative']/'openscene-v1.1'
with (root/'meta_datas/mini'/f"{case['selected_log']}.pkl").open('rb') as stream:frames=pickle.load(stream)
assert len(frames)>=12
scene=Scene.from_scene_dict_list(frames[:12],root/'sensor_blobs/mini',num_history_frames=4,num_future_frames=8,sensor_config=SensorConfig.build_all_sensors(include=[3]))
cfg=TransfuserConfig()
feature=TransfuserFeatureBuilder(cfg);target=TransfuserTargetBuilder(cfg)
features=feature.compute_features(scene.get_agent_input());targets=target.compute_targets(scene)
assert targets['trajectory'].shape==(8,3)
record=dict(status='NATIVE_INPUT_PREPARED',dataset_revision=case['revision'],log=case['selected_log'],frame_indices=list(range(12)),history_frames=4,future_frames=8,initial_token=scene.scene_metadata.initial_token,map=scene.scene_metadata.map_name,features={},targets={})
for name,items in [('features',features),('targets',targets)]:
 for key,value in items.items():
  assert torch.isfinite(value).all(),key
  record[name][key]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
cache=a.data_root/'prepared/diffusiondrive'/case['revision']/'native-training-cache'
folder=cache/case['selected_log']/scene.scene_metadata.initial_token;folder.mkdir(parents=True,exist_ok=True)
dump_feature_target_to_pickle(folder/(feature.get_unique_name()+'.gz'),features)
dump_feature_target_to_pickle(folder/(target.get_unique_name()+'.gz'),targets)
dataset=CacheOnlyDataset(str(cache),[feature],[target]);assert len(dataset)==1
loaded_features,loaded_targets=dataset[0]
for originals,loaded in [(features,loaded_features),(targets,loaded_targets)]:
 assert originals.keys()==loaded.keys()
 for key,value in originals.items():assert torch.equal(value,loaded[key])
record['cache_relative']=cache.relative_to(a.data_root).as_posix();record['native_cache_roundtrip_exact']=True
(a.output/'input.json').write_text(json.dumps(record,indent=2)+chr(10))
(a.work_root/'artifacts/diffusiondrive-training-input.json').write_text(json.dumps(record,indent=2)+chr(10))
print(json.dumps(record),flush=True)
