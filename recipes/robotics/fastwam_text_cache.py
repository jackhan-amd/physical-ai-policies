"""Run the publisher FastWAM text-cache builder on recorded LIBERO task text."""
import argparse,hashlib,importlib.util,inspect,json,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 for name in ['work-root','models-root','data-root','asset-root','output']:p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 source=a.work_root/'sources/faster-action-models';commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip();assert commit=='a5fa73101988870e51f04fe1e7be5da56dda3841'
 sys.path.insert(0,str(source/'FastWAM/src'))
 import torch,pandas as pd
 assert torch.version.hip and torch.cuda.device_count()==1
 props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
 torch.backends.cuda.preferred_blas_library('cublas');torch.manual_seed(42)
 data=json.loads((a.work_root/'artifacts/fastwam-finetune-assets.json').read_text());text=json.loads((a.work_root/'artifacts/fastwam-text-assets.json').read_text())
 native_assets=a.work_root/'runtimes/fastwam-native-assets'
 def link(dest,source):
  assert source.exists(),source
  dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():dest.symlink_to(source.resolve(),target_is_directory=source.is_dir())
  assert dest.resolve()==source.resolve()
 for item in text['assets']:
  native=native_assets/item['uri'];snapshot=a.models_root/item['root_relative']
  for file in item['files']:link(native/file['file'],snapshot/file['file'])
 link(native_assets/'Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth',a.asset_root/'Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth')
 os.environ.update(DIFFSYNTH_MODEL_BASE_PATH=str(native_assets),DIFFSYNTH_SKIP_DOWNLOAD='true')
 original=a.data_root/data['dataset_relative'];tasks=pd.read_parquet(original/'meta/tasks.parquet')
 assert 'task_index' in tasks.columns and all(isinstance(x,str) and x.strip() for x in tasks.index)
 shim=a.data_root/'prepared/fastwam'/data['revision']/'text-metadata';(shim/'meta').mkdir(parents=True,exist_ok=True)
 records=[dict(task_index=int(row['task_index']),task=task) for task,row in tasks.iterrows()]
 (shim/'meta/tasks.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+chr(10) for x in records))
 cache=a.data_root/'prepared/fastwam'/data['revision']/'text-cache'/text['assets'][0]['revision'];cache.mkdir(parents=True,exist_ok=True)
 spec=importlib.util.spec_from_file_location('native_fastwam_precompute',source/'FastWAM/scripts/precompute_text_embeds.py');native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
 from hydra import compose,initialize_config_dir
 from omegaconf import OmegaConf
 with initialize_config_dir(config_dir=str(source/'FastWAM/configs'),version_base='1.3'):
  cfg=compose(config_name='train',overrides=['task=libero_uncond_2cam224_1e-4','data=libero_2cam_lerobot_v30'])
 cfg.data.train.dataset_dirs=[str(shim)];cfg.data.train.text_embedding_cache_dir=str(cache);cfg.model.redirect_common_files=False
 (a.output/'native-config.json').write_text(json.dumps(OmegaConf.to_container(cfg,resolve=True),indent=2))
 calls=[];loads=[];original_load=torch.nn.Module.load_state_dict
 def audited_load(model,*args,**kwargs):
  result=original_load(model,*args,**kwargs);assert not result.missing_keys and not result.unexpected_keys,result
  loads.append(type(model).__name__);return result
 torch.nn.Module.load_state_dict=audited_load
 from fastwam.models.wan22.helpers.loader import WanTextEncoder
 original_forward=WanTextEncoder.forward
 def checked_forward(model,*args,**kwargs):
  assert all(x.device.type=='cuda' for x in model.parameters())
  value=original_forward(model,*args,**kwargs);assert value.device.type=='cuda' and torch.isfinite(value).all()
  calls.append(dict(shape=list(value.shape),dtype=str(value.dtype)));return value
 WanTextEncoder.forward=checked_forward
 inspect.unwrap(native.main)(cfg)
 assert loads and calls
 files=[]
 for file in sorted(cache.glob('*.pt')):
  payload=torch.load(file,map_location='cpu',weights_only=False)
  assert all(torch.isfinite(v).all() for v in payload.values() if isinstance(v,torch.Tensor))
  with file.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
  files.append(dict(file=file.name,bytes=file.stat().st_size,sha256=sha))
 assert len(files)>=len(records)
 result=dict(status='TEXT_EMBEDDINGS_READY',source_commit=commit,publisher_script='FastWAM/scripts/precompute_text_embeds.py',device=props.name,architecture=props.gcnArchName,visible_gpus=1,torch=torch.__version__,hip=torch.version.hip,dataset_revision=data['revision'],text_assets=text,task_records=records,gpu_encoder_calls=calls,checkpoint_loads=loads,text_cache_relative=str(cache.relative_to(a.data_root)),native_assets_relative=str(native_assets.relative_to(a.work_root)),files=files,scope='Recorded-task text preprocessing only; no fine-tuning or throughput claim')
 (a.work_root/'artifacts/fastwam-text-cache.json').write_text(json.dumps(result,indent=2));(a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
