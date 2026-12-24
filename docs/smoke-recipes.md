# Instinct smoke recipes

The SmolVLA case checks inference and three optimizer updates on one
Instinct. It replays the publisher's PickPlace dataset through the native LeRobot
policy and processor APIs. The dataset provides recorded robot observations;
the smoke does not operate a robot or run a simulator.

Alpamayo 2 Edge passed checkpoint-backed inference with its publisher's public
synthetic fixture. Its recorded PhysicalAI-AV navigation input also passed the
[serving check](serving-smokes.md#alpamayo-models). The original synthetic
fixture remains a separate API case.

## Storage

Run from this repository checkout. Select persistent model and data storage,
and a disposable work directory:

```bash
export WORK_ROOT=/path/to/storage/spikes/policy-smoke
export MODELS_ROOT=/path/to/storage/models/physical-ai-policies
export DATA_ROOT=/path/to/storage/data/physical-ai-policies
mkdir -p "$WORK_ROOT/project" "$WORK_ROOT/artifacts" "$WORK_ROOT/tmp" "$WORK_ROOT/cache"
mkdir -p "$MODELS_ROOT" "$DATA_ROOT"
git archive HEAD | tar -xf - -C "$WORK_ROOT/project"
python3.12 -m policy_lab fetch smolvla --storage-root "$WORK_ROOT" --execute
python3.12 -m policy_lab fetch alpamayo-2-edge --storage-root "$WORK_ROOT" --execute
cp recipes/common/prepare_envs.sh recipes/common/preflight.py \
  recipes/common/preflight_job.sh "$WORK_ROOT/"
cp tools/check_model_access.py tools/prepare_smoke_assets.py \
  tools/prepare_driving_data.py "$WORK_ROOT/"
```

Sources, virtual environments, caches, logs and temporary outputs live in
WORK_ROOT. Model snapshots and the saved smoke checkpoint live in MODELS_ROOT.
Recorded datasets and cached driving inputs live in DATA_ROOT. Before deleting
WORK_ROOT, collect the final result JSON, accepted log, environment freezes and
source hashes to local evidence storage. Deleting scratch does not remove the
persistent model or dataset files.

## Environment and assets

The supplied shell scripts use software versions `python 3.12.10` and `rocm 7.2.1`.
Activate an isolated environment with the recorded package versions before running. All installs go
to virtual environments in WORK_ROOT. Each model has a separate environment;
both read an isolated ROCm Torch base in the same scratch directory.

Alpamayo's published package pins Torch 2.8 and Torchvision 0.23 for its reference
stack. This recipe installs its source with `--no-deps` on the explicitly pinned
ROCm Torch 2.14.1 / Torchvision 0.29.1 base. Both model environments apply their
recorded package constraints. This is the locally reviewed ROCm configuration,
not an upstream AMD support claim.

```bash
bash "$WORK_ROOT/prepare_envs.sh" "$WORK_ROOT"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/smolvla/bin/python" "$WORK_ROOT/check_model_access.py" \
  --models-root "$MODELS_ROOT" --output "$WORK_ROOT/artifacts/model-access.json" \
  --catalog "$WORK_ROOT/project/configs/models.json" \
  lerobot/smolvla_base nvidia/Alpamayo2-Edge HuggingFaceTB/SmolVLM2-500M-Video-Instruct
"$WORK_ROOT/envs/smolvla/bin/python" "$WORK_ROOT/prepare_smoke_assets.py" \
  --models-root "$MODELS_ROOT" --access-record "$WORK_ROOT/artifacts/model-access.json" \
  --output "$WORK_ROOT/artifacts/checkpoints.json"
```

The acquisition helper uses registered model and backbone pins when the catalog
is supplied, and records resolved immutable revisions before downloading.
For the reviewed configuration, compare the resolved revisions to
[reviewed-smokes.json](../configs/reviewed-smokes.json) before execution. A newer
snapshot needs a separate review. Checkpoint payloads and their file hashes stay
in runtime storage. The [SmolVLA environment lock](../configs/environments/smolvla-instinct.txt)
records the reviewed packages; the
[Alpamayo environment lock](../configs/environments/alpamayo2-edge-instinct.txt)
records the synthetic-fixture inference environment.

The original login node needed the selected GCC runtime path for `libatomic`.
The preflight job also creates scratch-only library-name links for the installed
libdrm libraries used by ROCm SMI. No host libraries or drivers are changed.
ROCm SMI reported a generic Radeon label; the runtime's Instinct name,
rocminfo and PCI device 1002:74a0 identify the APU. See
[AMD's Instinct identification reference](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/instinct.html).

## Device preflight

Inspect current allocations before submitting a GPU job. The example reserves
one exclusive Instinct node but exposes only one GPU to PyTorch. Other APUs on
that node are not used by this smoke. Wait for each job before submitting the next.

```bash
bash "$WORK_ROOT/preflight_job.sh" "$WORK_ROOT" "$WORK_ROOT/envs/torch312-base/bin/python"
```

Preflight asserts Instinct and gfx942, then checks small FP32 and BF16 matrix
operations. Its result is a device check, not a model smoke pass.

## SmolVLA inference and fine-tuning

```bash
bash "$WORK_ROOT/project/recipes/common/run_model_smoke.sh" "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT" smolvla
```

The adapter uses episode 0, frame 0, batch one, seed 23 and ten denoising steps.
It renames the supplied top and wrist camera keys as in the publisher's
[SmolVLA guide](https://huggingface.co/docs/lerobot/smolvla). The inference check
requires a finite action chunk of shape [1, 50, 6] on the GPU.

Fine-tuning uses the checkpoint's native optimizer preset and expert-training
configuration: the vision encoder is frozen, expert-only training and state
projection training are enabled. The reviewed case had 99,880,992 trainable
parameters and mixed FP32/BF16 saved tensors, with AMP disabled. It checks finite
loss and gradients, changed parameters, three optimizer updates, a saved
checkpoint and finite inference after reload. It evaluates neither convergence
nor held-out quality.

The working adapter explicitly prefers the regular hipBLAS/rocBLAS path using
`torch.backends.cuda.preferred_blas_library("cublas")`. A sampled native stack
showed the original backward path spending CPU time in hipBLASLt Tensile
predicate selection. The alternative preference completed the smoke. This is
a workload-specific workaround, not a general performance recommendation.

Results are written under `artifacts/JOB_ID/smolvla/` in WORK_ROOT. The reloaded
checkpoint stays under `smoke-checkpoints/JOB_ID/smolvla/` in MODELS_ROOT.

## Alpamayo 2 Edge public synthetic fixture

```bash
bash "$WORK_ROOT/project/recipes/common/run_model_smoke.sh" "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT" alpamayo2-edge-fixture
```

The adapter executes the unchanged `raw_sample()` function from the publisher's
pinned `tests/test_inputs.py`, without importing the test runner or mocking the
model. The input has 22 blank frames across six camera IDs and 20 stationary
historical poses. It contains no real driving dataset samples.

The native strict loader reads the complete released checkpoint. Native input
preparation and trajectory generation then produce one candidate of 64 positions
and rotation matrices, checked for shape and finite values. The case uses BF16,
SDPA, a regular hipBLAS preference and the publisher CLI's sampling defaults:
seed 43, top-p 0.98, temperature 0.6, maximum generation length 256 and ten
diffusion steps. It does not measure representative throughput or driving quality.

The generated raw fixture stays under `prepared/alpamayo2-edge-upstream-fixture/`
in DATA_ROOT. Result JSON and output tensors stay in the scratch artifact folder;
collect accepted evidence before deleting WORK_ROOT.

## Alpamayo 2 Edge real-data input and inference

Obtain access to
[PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
with the same Hugging Face account used on the worker. Keep credentials outside
this repository. Then prepare the provided navigation example on the CPU:

```bash
bash "$WORK_ROOT/project/recipes/driving/_shared/alpamayo/setup/prepare_alpamayo_input.sh" \
  "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT"
```

If preparation succeeds, the decoded sample and its hash are stored under
`prepared/alpamayo2-edge/` in DATA_ROOT. The GPU adapter replays that exact native
input through the publisher CLI with BF16, SDPA, one trajectory set and one
candidate, seed 23 and acceleration disabled. It requires 64 finite future poses.

```bash
bash "$WORK_ROOT/project/recipes/common/run_model_smoke.sh" "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT" alpamayo2-edge
```

This standalone CLI command has no separate reviewed run. Recorded-input
inference is covered by the [serving recipe](serving-smokes.md#alpamayo-models);
[the Edge recipe](../recipes/driving/alpamayo-2-edge/README.md#bounded-native-joint-fine-tuning)
records the completed native joint fine-tuning check.

## Serving

See [Instinct serving checks](serving-smokes.md) for request/response validation,
model-specific workarounds and the serving-before-fine-tuning sequence.

The [GR00T recipe](../recipes/robotics/groot/README.md#bounded-droid-fine-tuning) records
its separate native DROID fine-tuning check, required video runtime and final
working launch command.
