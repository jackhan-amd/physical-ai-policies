"""Bound the released LIBERO training configuration without changing its mixture."""
import json
from omegaconf import OmegaConf

def build_config(a, output):
    data=json.loads((a.work_root/'artifacts/dit4dit-finetune-assets.json').read_text())
    cfg=OmegaConf.load(a.asset_root/'dit4dit/dit4dit_libero/config.yaml')
    cfg.framework.cosmos25.base_model=str(a.asset_root/'cosmos-diffusers-base')
    cfg.datasets.vla_data.data_root_dir=str(a.data_root/data['data_root_relative'])
    cfg.datasets.vla_data.per_device_batch_size=1
    cfg.datasets.vla_data.num_workers=0
    cfg.datasets.vla_data.video_backend='torchcodec'
    cfg.datasets.vla_data.max_action_dim=int(cfg.framework.action_model.action_dim)
    cfg.datasets.vla_data.max_state_dim=int(cfg.framework.action_model.state_dim)
    cfg.trainer.max_train_steps=3
    cfg.trainer.num_warmup_steps=0
    cfg.trainer.eval_interval=100
    cfg.trainer.save_interval=100
    cfg.trainer.logging_frequency=1
    cfg.trainer.pretrained_checkpoint=str(a.asset_root/'dit4dit/dit4dit_libero/final_model/pytorch_model.pt')
    cfg.trainer.is_resume=False
    cfg.trainer.enable_gradient_checkpointing=True
    cfg.trainer.compile={'module':'none'}
    cfg.run_root_dir=str(output.parent)
    cfg.run_id=output.name
    cfg.output_dir=str(output)
    cfg.wandb_entity=None
    return cfg,data
