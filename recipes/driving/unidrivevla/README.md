# UniDriveVLA

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket-adapter serving smokes passed using
recorded nuScenes observations. Native fine-tuning also passed the bounded
three-update check documented below.

[Publisher source](https://github.com/xiaomi-research/unidrivevla/tree/9ab5308c8146cd1124d11cbc315144852b56b5bb). Checkpoint revisions, native input hashes, effective
model settings and package locks are in the
[reviewed configurations](../../../configs/reviewed-smokes.json).

## Tested workload

The released Stage 3 nuScenes checkpoint is restored strictly, including the
planning, perception and LoRA parameters. The Qwen3-VL base and checkpoint-derived
anchors/VAE are constructor assets; they do not substitute for trained weights.
The native `QwenVL3APlanningHead.forward_test` handles the GPU request.

The recorded sample is `scene-0061`, token `f1e3d9d08f044c439ce86a2d6fcca57b`.
Input images have shape `1×6×3×544×960`, with real CAN state and four-step history.
Three independent requests returned finite `1×6×2` trajectories. The native
maneuver condition remains; future positions and masks are excluded. Instance
banks reset before each request.

The reviewed environment uses Python 3.12, PyTorch 2.5.1+rocm6.2 and the official
FlashAttention Triton AMD forward backend. Two small HIP patches fix CARAFE
half conversion and an aggregation build filename collision. An isolated GEOS
runtime preserves the publisher's Shapely API. Persistent MIOpen caching is
disabled. This serving environment uses FlashAttention 2.7.4 for evaluation.
Fine-tuning uses the separate FlashAttention 2.8.3 environment described below,
with native training dropout retained.

## Setup and execution

Follow the [native nuScenes recipe](../native/README.md) for pinned source and
checkpoint acquisition, isolated package installation, operator builds, data
preparation and the bounded serving command. The recipe includes both
models' independent paths and their required compatibility settings.

These checks cover one visible Instinct and three requests. They do not measure
steady-state throughput, task quality or closed-loop driving. See the
[benchmarking protocol](../../../docs/benchmarking.md) before extending the workload.

## Licensing

Source, weights and nuScenes data retain their separate terms. This repository
contains acquisition and execution recipes, not their payloads. Original
notices are retained in [the native recipe](../native/licenses).

## Bounded native fine-tuning

The released UniDriveVLA Stage 3 model completed three native optimizer updates
on one Instinct, followed by exact checkpoint reload and planning inference.
The training entry point is `custom_train_model` from the pinned publisher
source. It retains the native detection, map, motion, planning, occupancy,
depth and ego-status objectives. There is no VQA co-training or held-out quality
evaluation in this smoke.

The checkpoint is `owl10/UniDriveVLA_Nusc_Base_Stage3` revision
`29d3aa2203c65c42b9931035a171093ca478d79a`. All 3,069 released state tensors
loaded with matching keys and values after the native dtype conversion.
The constructor uses the same pinned Qwen3-VL base, learned anchors and exact
checkpoint-derived VAE as the serving recipe; the complete policy checkpoint
supplies the learned weights.

### Recorded training data

Training selects nuScenes Mini `scene-0061`, token
`f1e3d9d08f044c439ce86a2d6fcca57b`, at native annotation index five.
The image tensor is `[1,6,3,544,960]`: one current image from each of six cameras.
The native pipeline also produces four ego-history positions, six ego-future
positions, 62 annotated boxes/agents with twelve future positions each, nine
vector-map labels, camera depth targets and a `[1,200,200,16]` occupancy grid.

The sampler repeats this recorded example for the bounded update check. A small
selection wrapper forwards the publisher's sequence-sampler interface and keeps
the complete original annotation list available for future/history label
construction. Native augmentation and temporal instance-bank behavior remain
active. Preparation verifies three consecutive batches through that sampler.
The CPU preflight fixture hash describes the representative prepared batch;
the GPU runner rebuilds its own augmented batches from the same selected record.

Occupancy labels come from the community mirror
[Kevinwjw/Uniscene_mini_dataset](https://huggingface.co/datasets/Kevinwjw/Uniscene_mini_dataset/tree/bbcd7fe7f75cc86c973f5a2adb308e815ba74b9b),
at revision `bbcd7fe7f75cc86c973f5a2adb308e815ba74b9b`. The `gts.tar.gz` SHA-256 is
`0635d1383d8b99cce26a0344ec3ca3c4346f53907a06e82ea525acf7b1abba53`.
The helper checks the archive checksum and the native semantics-array contract.
Byte identity with the [official Occ3D archive](https://tsinghua-mars-lab.github.io/Occ3D/)
has not been established. The mirror's source revision and checksum are part of
this configuration's provenance.

### Software and effective settings

The isolated training environment uses Python 3.12.10, ROCm Torch 2.5.1,
DeepSpeed 0.14.4, the publisher MMCV 1.7.2 fork, FlashAttention 2.8.3 and Triton
3.1.0. The operator and GEOS setup follows the native serving recipe. The
[training package freeze](../../../configs/environments/unidrive-finetune-instinct.txt)
records the installed versions. The existing serving environment remains separate.

Parameters are BF16, with the publisher's native MMCV AMP contexts and DeepSpeed
BF16 mode. There are 765,541,132 trainable parameters, including the native LoRA
adapters. The attention modules retain dropout `0.1`. DeepSpeed ZeRO stage one
uses one GPU, batch size one and accumulation one, with no parameter or optimizer
CPU offload. The actual runner stops after three optimizer updates.

Native AdamW has configured LR `1e-4`, weight decay `1e-7`, betas `(0.9,0.999)`
and epsilon `1e-8`. DeepSpeed clips gradient norm at `1.0`. The native cosine
schedule retains 500 warmup iterations and minimum LR ratio `0.001`.
All 1,736 optimizer groups used the same observed LR in each update:
`3.333333e-5`, `2.510837e-5` and `8.4252e-6`. Configured parameter-group rules are
retained in the resolved configuration. The native EMA hook uses momentum
`0.0002`, update interval one and warmup 2,000.

The updates produced 1,676, 1,736 and 1,736 finite populated GPU gradient tensors.
Checked parameter probes changed on every update, all updated parameters remained
finite, and optimizer parameters/moment tensors stayed on the GPU.
The native MMCV checkpoint restored all 6,065 canonical state tensors, including
EMA buffers, with matching shapes, dtypes and byte hashes after an explicit
parameter perturbation. The reloaded planning head returned a finite `[1,6,2]`
trajectory from the recorded inference fixture. Future positions and masks were
excluded; the native maneuver condition was retained.

### Prepare and run

Complete the [native source/runtime, assets and input preparation](../native/README.md)
first, using the same external storage roots. Refresh `$WORK_ROOT/project` from
this repository. Run the following preparation in bounded CPU allocations:

```bash
bash recipes/driving/unidrivevla/finetuning/prepare_unidrive_finetune.sh "$WORK_ROOT"
bash recipes/driving/unidrivevla/finetuning/prepare_unidrive_training_labels.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/unidrivevla/finetuning/prepare_unidrive_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations. Run the GPU checks sequentially.
bash recipes/driving/unidrivevla/finetuning/run_unidrive_training_attention_test.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Continue after the upstream attention checks pass.
bash recipes/driving/unidrivevla/finetuning/run_unidrive_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The attention check calls the publisher's own variable-length packed-QKV tests
for head dimensions 32/128 and dropout 0/0.17, including forward/backward numerical
comparisons. All four passed on Instinct. The model run then exercises its actual
native dropout `0.1` and complete driving objective.

### Required compatibility settings

FlashAttention is pinned at `060c9188beec3a8b62b33a3bfa6d5d2d44975fab`.
A narrow package patch loads the optional `jingning` backward implementation
only when selected; the tested native split kernels remain unchanged.
Triton 3.1 is used with the existing Torch 2.5 operator ABI.

The native MMCV saver also serializes four rotary buffers that PyTorch declares
nonpersistent. Reload excludes only those declared names and verifies every
canonical parameter and persistent/EMA buffer exactly. Optional after-run LoRA
merge export is disabled to preserve the unmerged adapter checkpoint for this
comparison. Optimizer-state resume and merged-model export are not evaluated.

The [accepted configuration](../../../configs/reviewed-smokes.json) records the full
executed model/trainer settings, native loss names, dependency pins and input
provenance. Sustained throughput, convergence and driving quality remain unmeasured.
