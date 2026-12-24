# FastWAM and DiT4DiT

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket serving smokes passed for both baselines with publisher synthetic fixtures.

[Publisher repository](https://github.com/AMD-AGI/faster-action-models/tree/a5fa73101988870e51f04fe1e7be5da56dda3841)

## Source checkout

```bash
python3 -m policy_lab fetch fastwam
python3 -m policy_lab fetch fastwam --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### FastWAM baseline

Checkpoint reference: [yuanty/fastwam](https://huggingface.co/yuanty/fastwam).

Inputs: Images, state and text context. Outputs: Robot action chunk.

Initial evaluation reference: Supplied episode_perf helpers; separate LIBERO evaluation.

### DiT4DiT baseline

Checkpoint reference: [mondo-robotics/dit4dit-model](https://huggingface.co/mondo-robotics/dit4dit-model).

Inputs: Images, state and language instruction. Outputs: Robot action chunk.

Initial evaluation reference: Supplied latency worker; separate LIBERO evaluation.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS, synthetic input |
| WebSocket serving | SMOKE_PASS |
| FastWAM fine-tuning from released weights | SMOKE_PASS, recorded video and actions |
| DiT4DiT fine-tuning from released weights | SMOKE_PASS, recorded video and actions |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Use the supplied model-specific helpers and task checkpoints. Synthetic-input inference does not establish LIBERO task success. Compilation warmup, effective denoising steps, chunk length and compile counters belong in the run record. Prior measurements from another workspace require provenance review before import.

The adapters load each model once and send three requests through the publisher WebSocket server. FastWAM returns a 32×7 action chunk; DiT4DiT returns a 1×8×8 action tensor. Both use two denoising steps with compilation disabled. See [serving setup, input boundaries and commands](../../../docs/serving-smokes.md#fastwam-and-dit4dit).

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded FastWAM fine-tuning

The native FastWAM trainer completed three joint video/action updates on one
Instinct. Training uses `FastWAM/src/fastwam` and the publisher task
`libero_uncond_2cam224_1e-4` with `libero_2cam_lerobot_v30`. Serving above uses
the separate `src/fastwam-baseline` tree at the same locked source commit.
Each workflow has its own reviewed code and package configuration.

The training input is the complete LIBERO-spatial suite from
`yuanty/LIBERO-fastwam@ee018b997c430bb12b5bf3c892d744798c5a2f91`:
434 recorded episodes and 53,229 frames. Native preprocessing uses two cameras,
33 action-rate frames, nine video frames at 224×448, 32 seven-dimensional action
targets and eight-dimensional proprioception. The native processor fits its
min/max statistics across that suite. Recorded task instructions are encoded
with the publisher Wan T5 cache builder at context length 128. These are actual
video, state, action and language conditions.

The released `libero_uncond_2cam224.pt` restores the full MoT and proprio
weights strictly before the first loss. The pretrained VAE is loaded separately
and remains frozen. All 6,020,710,599 trainable parameters use BF16. Batch one,
three steps, accumulation one, AdamW learning rate `1e-4`, betas `(0.9, 0.95)`,
epsilon `1e-8`, weight decay `0.01` and gradient norm limit `1.0` are explicit.
The native cosine schedule has zero warmup steps in this three-step smoke.
Gradient checkpointing and compilation are disabled.

Both video and action losses were finite. All 1,651 populated gradient tensors
and AdamW updates ran on GPU; the checked video-expert weight changed at every
step. The native weights checkpoint was reloaded into the same core after an
explicit parameter perturbation, which the reload restored exactly. Native
action inference on the first real training observation returned a finite
32×7 chunk with two denoising steps. Only its current frame, current state and
recorded-task text context were supplied to that inference call.

### Prepare sources, packages and assets

Start with [storage and the isolated ROCm Torch base](../../../docs/smoke-recipes.md#storage).
Refresh `$WORK_ROOT/project` from this checkout, then fetch the locked source:

```bash
python3.12 -m policy_lab fetch fastwam --storage-root "$WORK_ROOT" --execute
bash recipes/robotics/faster-action-models/finetuning/prepare_fastwam_finetune.sh "$WORK_ROOT"
bash recipes/robotics/faster-action-models/finetuning/prepare_fastwam_training_source.sh "$WORK_ROOT"
```

Use persistent storage for the model files. An existing verified asset directory
can be reused. For a new directory, acquire the two pinned files below with the
configured Hugging Face account:

```bash
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$MODEL_ROOT/huggingface" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export WORLD_MODEL_ASSET_ROOT="$MODEL_ROOT/auxiliary/fastwam-models"
"$WORK_ROOT/envs/fastwam-training/bin/hf" download yuanty/fastwam \
  libero_uncond_2cam224.pt --revision 8eaceeb24c3cc92ff2a9c9a9d266a4941b836705 \
  --local-dir "$WORLD_MODEL_ASSET_ROOT/fastwam"
"$WORK_ROOT/envs/fastwam-training/bin/hf" download Wan-AI/Wan2.2-TI2V-5B \
  Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --local-dir "$WORLD_MODEL_ASSET_ROOT/Wan-AI/Wan2.2-TI2V-5B"
```

Run acquisition and data validation in a bounded CPU allocation, with the site
Python/ROCm/GCC modules and GCC runtime path used in the other model recipes.

```bash
"$WORK_ROOT/envs/fastwam-training/bin/python" tools/prepare_fastwam_finetune_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
"$WORK_ROOT/envs/fastwam-training/bin/python" tools/prepare_fastwam_text_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT"
# Inspect allocations and wait for any previous GPU case before submission.
bash recipes/robotics/faster-action-models/finetuning/run_fastwam_text_cache.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" "$WORLD_MODEL_ASSET_ROOT"
bash recipes/robotics/faster-action-models/finetuning/prepare_fastwam_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" "$WORLD_MODEL_ASSET_ROOT"
bash recipes/robotics/faster-action-models/finetuning/run_fastwam_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" "$WORLD_MODEL_ASSET_ROOT"
```

The text-cache job uses the unchanged publisher encoder and task template.
Its JSONL metadata view comes directly from the recorded v3 task table; video
and action records are not rewritten. Model files stay in `MODEL_ROOT`, data
and text caches in `DATA_ROOT`, and source/environments/logs in disposable
`WORK_ROOT`. All model execution runs on the allocated Instinct.

### Tested compatibility settings

The [single-GPU logging patch](patches/fastwam-single-gpu-logging.patch) guards
an absent DeepSpeed plugin in the publisher's documented direct Python path.
The active trainer is native Accelerate without distributed sharding; AdamW
runs on GPU. Local setuptools 75.6.0 supplies the Python 3.12 distutils shim
needed when Accelerate inspects the installed DeepSpeed package.

The source unconditionally wraps VAE encoding in a full-graph CUDA graph.
The smoke binds the unchanged native encode method for eager execution to
honor the selected compilation-disabled profile. Native model and loss
calculations remain in use. Native TorchCodec 1.0.0 with the PyAV FFmpeg runtime
handles CPU video decoding because this Torchvision release has no VideoReader.
The package setup replaces the publisher CUDA Torch pins with the reviewed
ROCm Torch/vision pair and uses the compatible CPU TorchCodec wheel.

[Reviewed parameters](../../../configs/reviewed-smokes.json) and the
[training package lock](../../../configs/environments/fastwam-finetune-instinct.txt)
record the final working configuration. This is a three-update execution and
weights-reload check. Convergence, held-out task quality, optimizer-state resume
and training throughput were not evaluated. The separate DiT4DiT check is
described below.

## Bounded DiT4DiT fine-tuning

The publisher trainer in `DiT4DiT/DiT4DiT/training/train.py` completed three
joint video/action updates on one Instinct. This uses the current training tree;
the serving check uses `src/dit4dit-baseline` at the same locked source commit.
The complete `libero_all` mixture contains 1,693 recorded episodes and 273,465
frames across the object, goal, spatial and LIBERO-10 suites. The acquisition
tool pins each suite and copies the publisher modality JSON unchanged. The
native loader computes the training statistics from those records.

Each training example contains five two-camera composite frames at 224×448,
an eight-step action target and current state. The loader pads seven actual
action values to eight dimensions and eight state values to sixteen, matching
the released checkpoint. The action mask excludes the padding dimension.
The source loader's `v2.0` branch reads these datasets' v2.1 JSONL/parquet layout.
The raw videos and action records are unchanged.

The released checkpoint restored all 1,739 state tensors with matching keys
and values before training. The model has 10,641,307,643 parameters;
2,222,248,456 are trainable. The publisher freeze list keeps the text encoder
and VAE frozen. Model weights are BF16. Native DeepSpeed ZeRO-2 maintains FP32
optimizer partitions on GPU, with no CPU optimizer offload. Each native update
invokes AdamW once for each of its two parameter groups.

The smoke uses batch one, accumulation one, seed 42, gradient checkpointing,
no compilation and three updates. The action model and backbone each start at
`1e-4`; the base learning-rate setting is `3e-5`. AdamW uses betas `(0.9, 0.95)`,
epsilon `1e-8`, weight decay `1e-8` and gradient clipping `1.0`. The native cosine
schedule retains its configured minimum LR of `5e-7`. Warmup is set to zero
for this bounded check; the released long-run configuration uses 10,000 steps.
Repeated action diffusion training remains at four samples per example.

Both loss components, GPU master gradients and updated GPU weights were finite.
The checked optimizer partition values changed at every update. The native full
checkpoint was saved and reloaded into the same core after perturbing a checked
trainable parameter. Reload restored that parameter exactly and matched all
1,739 saved state tensors. Native action inference then returned a finite
1×8×8 result with four denoising steps, using only the first real observation's
current cameras, state and recorded instruction.

### Assets and execution

Start with the [isolated ROCm base](../../../docs/smoke-recipes.md#storage) and
[DiT4DiT model dependencies](../../../docs/serving-smokes.md#fastwam-and-dit4dit).
The reviewed training environment layers its own training pins over those
existing model dependencies. The package lock records the final stack;
a fresh installation of the inherited model stack needs its own check.
Use persistent model/data storage and a disposable work directory:

```bash
python3.12 -m policy_lab fetch dit4dit --storage-root "$WORK_ROOT" --execute
bash recipes/robotics/faster-action-models/finetuning/prepare_dit4dit_finetune.sh "$WORK_ROOT"
export WORLD_MODEL_ASSET_ROOT="$MODEL_ROOT/auxiliary/dit4dit-models"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$MODEL_ROOT/huggingface" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
"$WORK_ROOT/envs/dit4dit-training/bin/hf" download mondo-robotics/dit4dit-model \
  --revision 46237aebd3df427fcfb6a8ddc5ba5a3ab7b04a44 \
  --include 'dit4dit_libero/*' \
  --local-dir "$WORLD_MODEL_ASSET_ROOT/dit4dit"
"$WORK_ROOT/envs/dit4dit-training/bin/hf" download nvidia/Cosmos-Predict2.5-2B \
  --revision 0d37c7498f54cee3c599d438d895a0a4a8608064 \
  --local-dir "$WORLD_MODEL_ASSET_ROOT/cosmos-diffusers-base"
"$WORK_ROOT/envs/dit4dit-training/bin/python" tools/prepare_dit4dit_finetune_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
bash recipes/robotics/faster-action-models/finetuning/prepare_dit4dit_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" "$WORLD_MODEL_ASSET_ROOT"
# Inspect allocations and wait for previous GPU cases before submission.
bash recipes/robotics/faster-action-models/finetuning/run_dit4dit_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" "$WORLD_MODEL_ASSET_ROOT"
```

Run environment preparation, acquisition and input checks in bounded CPU
allocations. Reuse verified assets by pointing `WORLD_MODEL_ASSET_ROOT` at
their existing directory. The launcher starts one native distributed rank;
DeepSpeed ZeRO-2 is active even for this one-GPU check. W&B network logging is
disabled. Native TorchCodec performs CPU video decoding; all model, backward
and optimizer computation runs on the Instinct.

Before the final action inference, the adapter disables gradient checkpointing
on the Cosmos transformer and action model. The native prediction method uses
inference mode, which is incompatible with the training checkpoint wrapper.
This transition leaves the model weights and native prediction method intact.

The [reviewed configuration](../../../configs/reviewed-smokes.json) and
[training package lock](../../../configs/environments/dit4dit-finetune-instinct.txt)
record the tested settings. The check covers three updates and full weights
reload. Convergence, held-out task quality, full optimizer-state resume and
training throughput were not measured.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
