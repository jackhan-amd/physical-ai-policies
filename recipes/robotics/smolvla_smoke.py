"""Replay the publisher PickPlace data through native SmolVLA APIs.

Uses LeRobot's documented SmolVLA checkpoint, camera rename map and dataset.
The bounded optimizer loop follows its native offline-training API. No robot
hardware, environment rollout, convergence or task-success claim is made.
"""
import argparse
import copy
import faulthandler
from dataclasses import asdict
import json
from pathlib import Path

import torch
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAConfig, SmolVLAPolicy

parser = argparse.ArgumentParser()
parser.add_argument('--models-root', type=Path, required=True)
parser.add_argument('--data-root', type=Path, required=True)
parser.add_argument('--asset-record', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--optimizer-steps', type=int, default=3)
parser.add_argument('--dataset-revision', required=True)
parser.add_argument('--blas-backend', choices=['default', 'cublas', 'cublaslt'], default='cublas')
args = parser.parse_args()
assert 0 <= args.optimizer_steps <= 5
assert torch.version.hip and torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert 'Instinct' in props.name and 'gfx942' in props.gcnArchName
torch.backends.cuda.preferred_blas_library(args.blas_backend)
faulthandler.enable()
faulthandler.dump_traceback_later(180, repeat=True)
torch.manual_seed(23)
assets = {x['model']: x for x in json.loads(args.asset_record.read_text())}
checkpoint = args.models_root / assets['lerobot/smolvla_base']['checkpoint_relative']
backbone = args.models_root / assets['HuggingFaceTB/SmolVLM2-500M-Video-Instruct']['checkpoint_relative']
cfg = SmolVLAConfig.from_pretrained(str(checkpoint))
cfg.device = 'cuda'
cfg.vlm_model_name = str(backbone)
policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=cfg).to('cuda').eval()
dataset_id = 'lerobot/svla_so100_pickplace'
dataset_revision = args.dataset_revision
assert len(dataset_revision) == 40 and all(c in '0123456789abcdef' for c in dataset_revision)
data_dir = args.data_root / 'lerobot/svla_so100_pickplace' / dataset_revision
metadata = LeRobotDatasetMetadata(dataset_id, root=data_dir, revision=dataset_revision)
dataset = LeRobotDataset(dataset_id, root=data_dir, revision=dataset_revision,
                         episodes=[0], video_backend='pyav',
                         delta_timestamps={'action': [i / metadata.fps for i in cfg.action_delta_indices]})
loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
raw = next(iter(loader))
rename = {'observation.images.top': 'observation.images.camera1',
          'observation.images.wrist': 'observation.images.camera2'}
raw = {rename.get(k, k): v for k, v in raw.items()}
pre, post = make_pre_post_processors(cfg, str(checkpoint),
    preprocessor_overrides={'device_processor': {'device': 'cuda'}})
batch = pre(copy.deepcopy(raw))
args.output.mkdir(parents=True, exist_ok=True)
with torch.inference_mode():
    before = policy.predict_action_chunk(copy.deepcopy(batch))
torch.cuda.synchronize()
assert before.device.type == 'cuda' and torch.isfinite(before).all()
assert tuple(before.shape) == (1, cfg.chunk_size, cfg.action_feature.shape[0])
record = dict(device=props.name, architecture=props.gcnArchName, backend='rocm',
              torch=torch.__version__, hip=torch.version.hip, visible_gpus=1,
              seed=23, batch_size=1, dataset=dataset_id, dataset_revision=dataset_revision,
              blas_preference=str(torch.backends.cuda.preferred_blas_library()),
              episodes=[0], frame_index=0, camera_rename=rename,
              inference=dict(status='SMOKE_PASS', action_shape=list(before.shape),
                             finite=True, denoising_steps=cfg.num_steps),
              fine_tuning=dict(status='NOT_RUN'), quality_evaluation='NOT_RUN')
(args.output / 'actions-before.json').write_text(json.dumps(before.cpu().tolist()))
print('INFERENCE_SMOKE_PASS', flush=True)
record['status'] = 'PARTIAL'
(args.output / 'result.json').write_text(json.dumps(record, indent=2))
if args.optimizer_steps:
    policy.train()
    optimizer_cfg = cfg.get_optimizer_preset()
    optimizer = optimizer_cfg.build(policy.get_optim_params())
    print('OPTIMIZER_READY', flush=True)
    trainable = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    losses = []
    changed = False
    for step in range(args.optimizer_steps):
        print(f'FORWARD_STEP {step+1}', flush=True)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy.forward(copy.deepcopy(batch))
        assert torch.isfinite(loss)
        print(f'BACKWARD_STEP {step+1}', flush=True)
        loss.backward()
        gradients = [(n, p) for n, p in trainable if p.grad is not None]
        assert gradients and all(torch.isfinite(p.grad).all() for _, p in gradients)
        candidates = [(n, p) for n, p in gradients if torch.count_nonzero(p.grad)]
        assert candidates
        name, parameter = candidates[0]
        previous = parameter.detach().clone()
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], optimizer_cfg.grad_clip_norm)
        assert torch.isfinite(norm)
        optimizer.step()
        torch.cuda.synchronize()
        changed = changed or not torch.equal(previous, parameter.detach())
        losses.append(float(loss.detach()))
        print(f'OPTIMIZER_STEP {step+1} loss={losses[-1]:.6f}', flush=True)
    assert changed, 'Optimizer did not change the checked parameter'
    saved = args.models_root / 'smoke-checkpoints' / args.output.parent.name / 'smolvla'
    policy.save_pretrained(saved)
    pre.save_pretrained(saved)
    post.save_pretrained(saved)
    del optimizer, policy
    torch.cuda.empty_cache()
    reloaded = SmolVLAPolicy.from_pretrained(str(saved)).to('cuda').eval()
    with torch.inference_mode():
        after = reloaded.predict_action_chunk(copy.deepcopy(batch))
    torch.cuda.synchronize()
    assert torch.isfinite(after).all() and after.shape == before.shape
    (args.output / 'actions-after.json').write_text(json.dumps(after.cpu().tolist()))
    record['fine_tuning'] = dict(status='SMOKE_PASS', optimizer_steps=args.optimizer_steps,
        optimizer=asdict(optimizer_cfg), losses=losses, finite_gradients=True,
        checked_parameter_changed=changed, trainable_parameters=sum(p.numel() for _, p in trainable),
        checkpoint_reload_finite=True, convergence_evaluated=False,
        checkpoint_relative=str(saved.relative_to(args.models_root)))
record['status'] = 'SMOKE_PASS'
faulthandler.cancel_dump_traceback_later()
(args.output / 'result.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
