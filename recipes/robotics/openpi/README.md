# OpenPI: pi0 and pi0.5

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: pi0 and pi0.5 passed Instinct inference and native WebSocket serving smokes with the supplied ALOHA fixture.

[Publisher repository](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)

## Source checkout

```bash
python3 -m policy_lab fetch pi0
python3 -m policy_lab fetch pi0 --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### pi0

Checkpoint reference: [gs://openpi-assets/checkpoints/pi0_base](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479).

Inputs: Images, robot state and language instruction. Outputs: Robot action chunk.

Initial evaluation reference: Publisher examples; task-specific adaptation.

### pi0.5

Checkpoint reference: [gs://openpi-assets/checkpoints/pi05_base](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479).

Inputs: Images, robot state and language instruction. Outputs: Robot action chunk.

Initial evaluation reference: Publisher examples; task-specific adaptation.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS, synthetic input |
| WebSocket serving | SMOKE_PASS |
| pi0 fine-tuning from released weights | SMOKE_PASS |
| pi0.5 fine-tuning from released weights | SMOKE_PASS |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Keep the selected JAX or PyTorch implementation explicit. Base checkpoints are for adaptation; use a matching task checkpoint for success-rate evaluation. The publisher distributes the base checkpoints through Google Cloud Storage.

The [serving adapter](serving/openpi_serve.py) uses the native PyTorch policy on HIP; JAX is restricted to CPU conversion and tree utilities. See [setup and execution](../../../docs/serving-smokes.md#pi0-and-pi05).

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded pi0 fine-tuning

The [bounded wrapper](finetuning/openpi_finetune_smoke.py) calls the publisher's
`scripts/train_pytorch.py` training loop with `pi0_aloha_sim`. The native model,
flow-matching loss, AdamW optimizer, schedule, gradient checkpointing and save
functions remain in use. It starts from the released pi0 base checkpoint,
converted with the publisher tool to BF16 and loaded into an FP32 model.

The dataset is `lerobot/aloha_sim_transfer_cube_human` at revision
`8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed`: 50 recorded ALOHA simulation
episodes and 20,000 frames. The native normalization script uses a bounded
512-frame subset, batch 32, two workers. This subset supports an execution
smoke; it is not an evaluation or convergence protocol. Its statistics hash is
in the reviewed configuration.

Training uses one Instinct, FP32 parameters, batch one, no gradient accumulation,
three optimizer steps and no compilation. All 3,501,372,176 parameters are
trainable. Native AdamW uses betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay
`1e-10` and gradient clipping at `1.0`. The original 1,000-step warmup, peak
learning rate `2.5e-5`, 30,000-step decay and final rate `2.5e-6` remain unchanged.
The smoke only exercises the first three warmup updates.

All native losses, populated GPU gradients and updated parameters were finite;
the checked parameter changed at every update. The final saved model reloads
strictly and the checked weight matches exactly. Sampling from the first real
training observation returns finite `1×50×32` normalized actions. The model's
32-wide internal action representation includes padding for the 14-dimensional
ALOHA embodiment; these are not 32 independent physical controls.

Prepare the [OpenPI environment and converted base weights](../../../docs/serving-smokes.md#pi0-and-pi05)
first, then refresh `$WORK_ROOT/project` from this checkout:

```bash
# CPU data acquisition, native video runtime and normalization preparation.
bash recipes/robotics/openpi/finetuning/prepare_openpi_finetune.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect current allocations. Submit only after another GPU smoke has finished.
bash recipes/robotics/openpi/finetuning/run_openpi_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The reviewed Torchvision version has no `VideoReader`; the preparation script
installs TorchCodec's CPU wheel and links the existing PyAV FFmpeg libraries
inside scratch storage. LeRobot selects its native TorchCodec decoder. Video
and JAX utilities run on CPU; model forward, backward and optimizer steps run
on the ROCm GPU. No global Python, driver or FFmpeg installation is changed.
External experiment tracking is disabled.

The native saver retains model and optimizer artifacts. The check validates
model save/reload and inference, not optimizer-state resume, convergence,
held-out task quality or steady-state throughput. The separate pi0.5 case below
uses its own checkpoint, task and data.

## Bounded pi0.5 fine-tuning

The same native trainer also passed `pi05_libero` on one Instinct. The released
pi0.5 base checkpoint is independent of pi0. The selected data are episode 0
of `physical-intelligence/libero` at revision
`a4336d589d589045d1c56423ffdf3b88a0e19b1f`: 214 recorded simulator frames for
placing mugs on plates. The native loader receives `episodes=[0]` and the pinned
local dataset root. The original v2.0 metadata, task text, images, state and
action labels remain intact; LeRobot's backwards-compatible reader handles them.
The other episodes are outside this smoke.

Normalization uses 64 real frames from that episode through the publisher's
statistics script. Training uses FP32, batch one, three steps, gradient
checkpointing and all 3,616,757,520 parameters. Native optimizer
settings remain unchanged: AdamW betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay
`1e-10`, gradient clipping `1.0`, 10,000 warmup steps and peak/final learning
rate `5e-5`. This smoke only exercises the first three warmup updates. The
PyTorch trainer does not implement EMA, despite the shared config's EMA field.

All populated gradients and updated parameters were finite, and the checked
weight changed at each update. Strict reload matched the checked parameter;
sampling from the real observation returned finite `1×10×32` normalized model
actions. The native LIBERO embodiment uses seven action dimensions; the model
representation includes padding.

```bash
bash recipes/robotics/openpi/finetuning/prepare_openpi_finetune.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" pi05
# Wait for the previous GPU job before submission.
bash recipes/robotics/openpi/finetuning/run_openpi_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" pi05
```

The [reviewed case](../../../configs/reviewed-smokes.json) contains the exact
checkpoint/data pins, normalization hash, effective configuration and code
hashes. The same video-runtime, storage and GPU placement rules as pi0 apply.
This is an execution and save/reload check; convergence, held-out quality,
optimizer-state resume and throughput remain unmeasured.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
