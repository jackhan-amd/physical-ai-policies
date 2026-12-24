"""Select the publisher LIBERO training example and explicit smoke bounds."""
import json,os,subprocess,sys
from pathlib import Path

def build_config(a,output_dir):
 source=a.work_root/'compat-sources/fastwam-training'
 assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()=='a5fa73101988870e51f04fe1e7be5da56dda3841'
 sys.path.insert(0,str(source/'FastWAM/src'))
 from fastwam.utils.config_resolvers import register_default_resolvers
 from hydra import compose,initialize_config_dir
 register_default_resolvers()
 data=json.loads((a.work_root/'artifacts/fastwam-finetune-assets.json').read_text())
 text=json.loads((a.work_root/'artifacts/fastwam-text-cache.json').read_text());assert text['status']=='TEXT_EMBEDDINGS_READY'
 os.environ.update(DIFFSYNTH_MODEL_BASE_PATH=str(a.work_root/text['native_assets_relative']),DIFFSYNTH_SKIP_DOWNLOAD='true')
 with initialize_config_dir(config_dir=str(source/'FastWAM/configs'),version_base='1.3'):
  cfg=compose(config_name='train',overrides=['task=libero_uncond_2cam224_1e-4','data=libero_2cam_lerobot_v30'])
 cfg.data.train.dataset_dirs=[str(a.data_root/data['dataset_relative'])]
 cfg.data.train.text_embedding_cache_dir=str(a.data_root/text['text_cache_relative'])
 cfg.data.train.video_backend='torchcodec'
 cfg.batch_size=1;cfg.num_workers=0;cfg.max_steps=3;cfg.log_every=1;cfg.save_every=0;cfg.eval_every=0;cfg.seed=42
 cfg.output_dir=str(output_dir);cfg.wandb.enabled=False
 cfg.model.redirect_common_files=False;cfg.model.skip_dit_load_from_pretrain=True
 cfg.model.action_dit_pretrained_path=None;cfg.model.mot_checkpoint_mixed_attn=False
 cfg.model.compile_training_denoise=False;cfg.model.load_text_encoder=False
 cfg.resume=str(a.asset_root/'fastwam/libero_uncond_2cam224.pt');assert Path(cfg.resume).is_file()
 return cfg,data,text
