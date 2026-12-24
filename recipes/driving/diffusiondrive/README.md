# DiffusionDrive

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference, WebSocket serving and native fine-tuning smokes passed with recorded driving inputs.

[Publisher repository](https://github.com/hustvl/DiffusionDrive/tree/9b52ed0ec06b073d82d6f392ab084c7b301c8681)

## Source checkout

```bash
python3 -m policy_lab fetch diffusiondrive
python3 -m policy_lab fetch diffusiondrive --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### DiffusionDrive

Checkpoint reference: [publisher checkpoint table](https://github.com/hustvl/DiffusionDrive/tree/9b52ed0ec06b073d82d6f392ab084c7b301c8681).

Inputs: Driving sensor observations and ego state. Outputs: Planning trajectory.

Initial evaluation reference: NAVSIM; separate nuScenes checkpoint.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, native NAVSIM Lightning |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

This diffusion planner is a comparison baseline without language reasoning. Use the checkpoint and NAVSIM version named by the publisher. Keep denoising steps, anchors and sensor inputs fixed when measuring latency.

The [diffusiondrive adapter](serving/diffusiondrive_serve.py) runs native policy inference through the pinned OpenPI transport. See [the serving recipes](../../../docs/serving-smokes.md) for the recorded input, software versions and execution command.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded native fine-tuning

The publisher NAVSIM training entry point completed three updates from the
released `diffusiondrive_navsim_88p1_PDMS` checkpoint on one Instinct. The check
uses one real scene from the published OpenScene mini log. Frames 0–3 form the
history, and frames 4–11 supply eight future ego poses across four seconds.
The native builders also use the current object annotations and official
NuPlan map for `us-nv-las-vegas-strip`. These targets come from recorded data.

The native training cache contains camera features `[3,256,1024]`, LiDAR features
`[1,256,256]`, status `[8]`, a future trajectory `[8,3]`, 30 object slots and the
BEV semantic target `[128,256]`. Cache save/load preserves every tensor exactly.
The GPU trainer reads this cache through the publisher `CacheOnlyDataset` and
`AgentLightningModule`. Batch one repeats that single scene for three epochs,
with one update per epoch. Validation is disabled; there is no held-out result.

All 60,715,407 trainable parameters use FP32 weights with native BF16 mixed
precision. Each update produced finite loss, 546 finite populated GPU gradient
tensors and changed GPU weight probes. The native loss includes trajectory,
object classification, object box and BEV semantic terms. The published V2 path
reported its `diffusion_loss` field as zero for these updates; that field is
not evidence of a separately exercised diffusion-loss objective.

The native AdamW setup uses base LR `6e-4` and weight decay `1e-4`. The publisher
`WarmupCosLR` retains three warmup epochs, a 100-epoch cosine horizon and minimum
LR `1e-6`. Its parameter groups and loss weights are retained in the effective
model configuration. Seed is 42, accumulation is one and compilation is off.
The check leaves native augmentations and optimizer behavior unchanged.

All 763 released state tensors loaded with matching keys and values. A native
Lightning checkpoint was saved and reloaded into the same module after an
explicit trainable-parameter perturbation. Reload restored the parameter and
all saved state tensors exactly. The reloaded model then returned a finite
1×8×3 trajectory on GPU using current camera, LiDAR and status features alone.
Future targets were excluded from inference.

### Prepare and run

Use the [storage setup and isolated ROCm base](../../../docs/smoke-recipes.md#storage).
The [NAVSIM environment recipe](../_shared/navsim/setup/prepare_navsim.sh) and
[reviewed package lock](../../../configs/environments/navsim-instinct.txt) describe
the model stack. Refresh `$WORK_ROOT/project`, then prepare sources and assets
in bounded CPU allocations:

```bash
python3.12 -m policy_lab fetch diffusiondrive --storage-root "$WORK_ROOT" --execute
bash recipes/driving/_shared/navsim/setup/prepare_navsim.sh "$WORK_ROOT"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/navsim/bin/python" tools/prepare_driving_serving_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT" \
  --only diffusiondrive --only resnet34 --only openscene-mini
"$WORK_ROOT/envs/navsim/bin/python" tools/prepare_recorded_driving_case.py \
  --work-root "$WORK_ROOT" --data-root "$DATA_ROOT" --only openscene-mini
python3.12 tools/prepare_navsim_anchors.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT"
python3.12 tools/prepare_navsim_maps.py \
  --work-root "$WORK_ROOT" --data-root "$DATA_ROOT"
bash recipes/driving/diffusiondrive/finetuning/prepare_diffusiondrive_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for previous GPU cases before submission.
bash recipes/driving/diffusiondrive/finetuning/run_diffusiondrive_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The [map acquisition helper](../../../tools/prepare_navsim_maps.py) verifies the
publisher archive by SHA256. It retains the map license in external data
storage. The [anchor helper](../../../tools/prepare_navsim_anchors.py) verifies the
unchanged publisher trajectory clusters. Neither payload is redistributed here.

### Compatibility settings and scope

The pinned scheduler passes a logging-only `verbose` argument removed from the
reviewed PyTorch scheduler API. The adapter accepts that argument and delegates
to the current base initializer. Native scheduler state and LR calculations
remain unchanged. The published Lightning checkpoint is loaded with
`weights_only=False` only at its pinned path.

Lightning tears down its device strategy before the final callback. The reload
check explicitly moves the module back to the GPU and verifies every parameter
before action inference. This step concerns checkpoint verification after fit.
Training forward, backward and optimization already ran on the Instinct.

The [reviewed configuration](../../../configs/reviewed-smokes.json) records the
full effective model settings, including class defaults and input fingerprints.
This is a three-update check on one recorded scene. Convergence, held-out driving
quality, closed-loop PDMS, optimizer-state resume and training throughput were
not evaluated.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
