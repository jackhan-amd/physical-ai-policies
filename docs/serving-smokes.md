# Serving checks on Instinct

The reviewed cases exercise policy requests and responses on one Instinct.
Each model has separate inference, serving and fine-tuning states. New
fine-tuning work follows a review of that model's serving path.

## Reviewed configurations

| Model | Publisher path | Supplied input | Response checked |
|---|---|---|---|
| SmolVLA | Native LeRobot Zenoh policy server and RemoteClient | Recorded PickPlace frame, top/wrist RGB and six-joint state | 50×6 finite canonical actions |
| GR00T N1.7 | Native `PolicyServer` ZMQ service | Publisher synthetic Droid observation | Finite end-effector, gripper and joint action chunks |
| Alpamayo 2 Edge | OpenPI transport adapter with native sampler | Recorded navigation-manifest input | Finite 64-pose position and rotation trajectories |
| Alpamayo 1.5 | OpenPI transport adapter with native sampler | Recorded four-camera, four-frame publisher input | Finite 64-pose position and rotation trajectories |
| Alpamayo 2 Super | OpenPI transport adapter with native sampler | Recorded six-camera, four-frame trajectory input | Finite 64-pose position and rotation trajectories |
| OpenVLA | `vla-scripts/deploy.py` REST handler | Zero-valued 256×256 RGB image and `do something` | 7 finite action values |
| pi0, pi0.5 | OpenPI WebSocket server and PyTorch policy | `aloha_policy.make_aloha_example`; synthetic camera pixels and state | 50×14 finite action chunk |
| Octo | OpenPI transport adapter around native `OctoModel.sample_actions` | Publisher checkpoint `example_batch.msgpack` | 1×4×7 finite actions |
| DiffusionDrive | OpenPI transport adapter around native `Agent.forward` | OpenScene four-frame history and native camera/LiDAR/status feature builders | 1×8×3 finite trajectory |
| AutoVLA | OpenPI transport adapter around native `AutoVLA.predict` | OpenScene three-camera, four-frame history and native driving features | 10×3 finite trajectory |
| UniDriveVLA | Adapter around native planning head | Recorded nuScenes six-camera observation, CAN and history | 1×6×2 finite trajectory |
| OpenDriveVLA | Adapter around native generation and learned UniAD vision tower | Recorded nuScenes six-camera observation and native prompt | Six raw finite coordinate pairs |
| SimLingo | OpenPI transport adapter around native `DrivingModel.forward` | Native dataset/collator, recorded driving observation | 1×10×2 waypoints and 1×20×2 route |
| FastWAM | DiT4DiT WebSocket server with a thin `infer_action` adapter | `episode_perf.py:build_inputs`; two-camera tensor, synthetic text context and proprioception | 32×7 finite action chunk |
| DiT4DiT | WebSocket server with native `predict_action` | `dit4dit_latency_worker.py:capture_request`, LIBERO interface | 1×8×8 finite action tensor |

Each case loads the released model once, sends three requests to a loopback
service, checks the responses and stops its own server. Execution used one
visible Instinct (`gfx942`). PyTorch and ROCm versions vary by model; each case
links its package lock. Octo uses ROCm JAX 0.4.35. Checkpoint loading checks
reject missing and unexpected parameters. GR00T, OpenVLA, OpenPI and
FastWAM/DiT4DiT use synthetic fixtures. Octo uses its released serialized
example batch. The driving cases use recorded observations.
Throughput, closed-loop behavior and task success remain unmeasured.

[Reviewed configurations](../configs/reviewed-smokes.json) contain the source
commits, adapter hashes, parameters and package locks. Request latency samples
stay in local run records because three calls, including a cold call, do not
support a steady-state throughput claim.

## Storage and source setup

Set these variables to directories you control. Keep `MODEL_ROOT` and
`DATA_ROOT` on persistent storage. `WORK_ROOT` is disposable.

```bash
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export WORK_ROOT=/scratch/policy-serving
export MODEL_ROOT=/storage/models/policies
export DATA_ROOT=/storage/data/policies
mkdir -p "$WORK_ROOT/project" "$WORK_ROOT/artifacts" "$WORK_ROOT/tmp"
git archive HEAD | tar -x -C "$WORK_ROOT/project"
python3 -m policy_lab fetch openvla --storage-root "$WORK_ROOT" --execute
python3 -m policy_lab fetch fastwam --storage-root "$WORK_ROOT" --execute
```

The repository contains adapters and recipes. `policy_lab fetch` acquires the
pinned upstream model code as an external checkout under the work directory.
Weights and datasets are downloaded separately; they are not copied into Git.

Create the isolated ROCm PyTorch base described in
[`prepare_envs.sh`](../recipes/common/prepare_envs.sh), or use an existing base
with the exact reviewed PyTorch and torchvision versions. Do not replace a
shared environment. The model scripts use `.pth` references to that base and
install model-specific dependencies in their own virtual environments.

## OpenVLA

```bash
bash recipes/robotics/openvla/setup/prepare_openvla.sh "$WORK_ROOT"
"$WORK_ROOT/envs/openvla/bin/python" tools/catalog_asset_inventory.py \
  --catalog configs/models.json --models-root "$MODEL_ROOT" \
  --output "$WORK_ROOT/artifacts/serving-asset-inventory.json"
"$WORK_ROOT/envs/openvla/bin/python" tools/fetch_model_snapshot.py \
  --inventory "$WORK_ROOT/artifacts/serving-asset-inventory.json" \
  --models-root "$MODEL_ROOT" --model openvla \
  --output "$WORK_ROOT/artifacts/openvla-checkpoint.json"
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" openvla
```

The adapter keeps the upstream REST handler, using eager attention in place of
its CUDA FlashAttention2 default. It appends the native training token `29871`
and the matching attention-mask entry together. The native action method then
sees the token and skips its own token-only append. Normalization uses the
checkpoint's `bridge_orig` statistics.

## pi0 and pi0.5

[`prepare_openpi.sh`](../recipes/robotics/openpi/setup/prepare_openpi.sh) creates the model
environment. [`fetch_gcs_checkpoint.py`](../tools/fetch_gcs_checkpoint.py) pins
each public checkpoint object by generation and verifies MD5 or CRC32C.
[`convert_openpi.sh`](../recipes/robotics/openpi/setup/convert_openpi.sh) runs the supplied
JAX-to-PyTorch converter on the CPU and copies normalization assets alongside
the converted weights. The reviewed configurations contain both the source
manifest digest and the converted weight digest.

The GPU adapter uses `pi0_aloha` or `pi05_aloha`, the supplied ALOHA observation
factory, `trossen` normalization, seed 42 and ten denoising steps. It disables
the config's compile mode and uses the publisher's selective BF16 casting.
JAX handles CPU tree operations; action inference uses HIP PyTorch, with all
model parameters checked on the GPU.

```bash
bash recipes/robotics/openpi/setup/prepare_openpi.sh "$WORK_ROOT"
for model in pi0 pi05; do
  "$WORK_ROOT/envs/openvla/bin/python" tools/fetch_gcs_checkpoint.py \
    --bucket openpi-assets --prefix "checkpoints/${model}_base" --model "$model" \
    --models-root "$MODEL_ROOT" --output "$WORK_ROOT/artifacts/$model-checkpoint.json"
done
bash recipes/robotics/openpi/setup/convert_openpi.sh "$WORK_ROOT" "$MODEL_ROOT"
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" pi0
# Submit pi05 after pi0 finishes, using the same command with pi05 as the last argument.
```

## FastWAM and DiT4DiT

The serving adapters are
[`fastwam_serve.py`](../recipes/robotics/faster-action-models/serving/fastwam_serve.py) and
[`dit4dit_serve.py`](../recipes/robotics/faster-action-models/serving/dit4dit_serve.py). Their environments are
recorded in [FastWAM](../configs/environments/fastwam-instinct.txt) and
[DiT4DiT](../configs/environments/dit4dit-instinct.txt) package locks. The reviewed
runs reused an existing isolated ROCm base and dependency overlays without
changing them. A fresh installation from these locks still needs its own check.

Set `WORLD_MODEL_ASSETS` to the persistent directory holding the publisher
assets in this layout:

```text
WORLD_MODEL_ASSETS/
  fastwam/libero_uncond_2cam224.pt
  Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  dit4dit/dit4dit_libero/config.yaml
  dit4dit/dit4dit_libero/dataset_statistics.json
  dit4dit/dit4dit_libero/final_model/pytorch_model.pt
  cosmos-diffusers-base/
```

Use the publisher's model download instructions at the pinned source commit.
`verify_checkpoint_file.py` compares an existing file with the immutable
Hugging Face LFS SHA256 before reusing it. DiT4DiT stages a local configuration
copy that points to the persistent Cosmos assets. It leaves the stored source
configuration and weights unchanged.

```bash
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" fastwam "$WORLD_MODEL_ASSETS"
# Submit DiT4DiT after FastWAM finishes; keep GPU cases sequential.
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" dit4dit "$WORLD_MODEL_ASSETS"
```

Both smokes use two denoising steps with compilation disabled. WebSocket client
keepalive pings are disabled during the bounded synchronous call. FastWAM uses
its supplied precomputed synthetic text context, so its text encoder is outside
this case. DiT4DiT processes the language instruction through its native model.

## Octo

The [Octo adapter](../recipes/robotics/octo/serving/octo_serve.py) retains native
`OctoModel.sample_actions` and uses the pinned OpenPI WebSocket transport. It
checks the serialized example batch released with `octo-base-1.5`, seed 42 and
`bridge_dataset` normalization. This establishes serving through an adapter;
Octo does not supply this server integration.

The reviewed stack uses JAX and ROCm plugins 0.4.35, Flax 0.8.5 and ROCm module
6.3.4. The [environment recipe](../recipes/robotics/octo/setup/prepare_octo.sh) installs this
stack separately. Its JAX line follows the [AMD installation guide](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.1/install/3rd-party/jax-install.html).
The adapter restores the removed `jax.random.KeyArray` type alias for the older
Octo source. TensorFlow is restricted to CPU utility work; the parameters and
action outputs are checked on the ROCm GPU. Because the plugin reports the
generic name `AMD Radeon Graphics`, hardware identification also checks the
`rocminfo` marketing name and `gfx942` ISA.

```bash
bash recipes/robotics/octo/setup/prepare_octo.sh "$WORK_ROOT"
# Acquire the pinned Octo checkpoint with fetch_model_snapshot.py, using --model octo.
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" octo
```

## DiffusionDrive and AutoVLA

These cases use the released OpenScene mini log
`2021.06.09.14.58.55_veh-35_01894_02311`, frames 0–3 at 2 Hz.
[`prepare_driving_serving_assets.py`](../tools/prepare_driving_serving_assets.py)
downloads a bounded publisher dataset subset and the matching checkpoints.
[`prepare_recorded_driving_case.py`](../tools/prepare_recorded_driving_case.py)
extracts the selected log without changing its observations.

[DiffusionDrive](../recipes/driving/diffusiondrive/serving/diffusiondrive_serve.py) uses the native
camera, LiDAR and vehicle-status feature builders before transport, followed by
`Agent.forward` on the GPU. It retains the supplied model configuration and
clustered trajectory anchors. Its eight future poses span four seconds.

[AutoVLA](../recipes/driving/autovla/serving/autovla_serve.py) uses the native recorded-driving
feature builder and the camera-path extraction from the supplied nuPlan
preprocessor. The model reads three camera views, each with four frames. It
uses the published inference configuration: CoT enabled, `max_length=2048`,
temperature 0.01, top-k 0 and top-p 1. LoRA is disabled, matching the publisher's
released-checkpoint evaluation command. Ten future poses span five seconds.

Both adapters expose native policy inference through the pinned OpenPI WebSocket
transport. The [NAVSIM setup recipe](../recipes/driving/_shared/navsim/setup/prepare_navsim.sh) creates the
isolated environment. Package versions are in the [NAVSIM environment lock](../configs/environments/navsim-instinct.txt).
The trusted publisher Lightning files require `weights_only=False` with the
selected PyTorch version; their state-dict loads are checked for missing and
unexpected keys.

```bash
# After acquiring the pinned sources, model assets and selected recorded log:
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" diffusiondrive
# Submit autovla after diffusiondrive finishes, using autovla as the final argument.
```

## SimLingo

The [SimLingo environment recipe](../recipes/driving/simlingo/setup/prepare_simlingo.sh) uses
PyTorch 2.5.0+rocm6.2, ROCm module 6.2.4 and complete CPython 3.10.19. Python is
installed in disposable storage from a checksum-pinned standalone release;
the host Python is unchanged. CARLA 0.9.15 is a client-side utility dependency.
This case runs the learned policy and does not start a CARLA simulator.

The [input preparation](../recipes/driving/simlingo/setup/prepare_simlingo_input.py) uses the
publisher's `Data_Driving` dataset and `DataModule.dl_collate_fn`. The selected
recorded route is `Town10_Rep0_Town10HD_Scenario4_28_route0_01_12_02_13_38`,
sample 0, measurement `0010.json.gz`. Image augmentation, QA and commentary
sampling are disabled for this driving-only case. The input contains only the
native inference prompt, with no training answer. Its camera tensor is
`[1,1,2,3,448,448]`: one observation, split into two image patches.

The [serving adapter](../recipes/driving/simlingo/serving/simlingo_serve.py) loads the released
checkpoint strictly, keeps native language generation enabled with its
100-token limit, and returns waypoints and route predictions. Parameters use
BF16 with BF16 autocast. The [package lock](../configs/environments/simlingo-instinct.txt)
records the tested versions, including headless OpenCV and `line_profiler`.
This input came from a training route and establishes execution, without a
held-out quality claim.

```bash
bash recipes/driving/simlingo/setup/prepare_simlingo.sh "$WORK_ROOT"
"$WORK_ROOT/envs/simlingo310/bin/python" recipes/driving/simlingo/setup/prepare_simlingo_input.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" simlingo
```

## GR00T N1.7

The [environment recipe](../recipes/robotics/groot/setup/prepare_groot.sh) and
[native ZMQ adapter](../recipes/robotics/groot/serving/groot_serve.py) exercise the publisher's
`PolicyServer` and `Gr00tPolicy.get_action`. Both GR00T and its Cosmos-Reason2-2B
backbone use released weights. Strict loading checks reject missing, unexpected
or mismatched parameters; the upstream CI weight-skipping flag is disabled.

The publisher's `_build_observation` fixture supplies batch-one synthetic Droid
observations with seed 42. Three requests return finite relative end-effector,
gripper and joint action chunks. The native SDPA fallback is used without
FlashAttention. This fixture establishes the API path, without a robot task
success or throughput claim.

```bash
bash recipes/robotics/groot/setup/prepare_groot.sh "$WORK_ROOT"
"$WORK_ROOT/envs/groot/bin/python" tools/check_serving_asset_access.py \
  --models-root "$MODEL_ROOT" --output "$WORK_ROOT/artifacts/access-recheck.json"
"$WORK_ROOT/envs/groot/bin/python" tools/fetch_model_snapshot.py \
  --inventory "$WORK_ROOT/artifacts/access-recheck.json" --model groot-backbone \
  --models-root "$MODEL_ROOT" --hub-cache \
  --output "$WORK_ROOT/artifacts/groot-backbone-checkpoint.json"
# Acquire the pinned GR00T checkpoint with catalog_asset_inventory.py and
# fetch_model_snapshot.py, writing artifacts/groot-n1.7-checkpoint.json.
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" groot-n1.7
```

## Alpamayo models

The [serving adapter](../recipes/driving/_shared/alpamayo/serving/alpamayo_serve.py) sends prepared model
inputs over the pinned OpenPI WebSocket transport. Each request runs the native
trajectory sampler and returns predicted positions and rotations. Three
requests passed on one Instinct for Edge, 1.5 and Super, with BF16 weights and SDPA.
The configured sampling settings are seed 42, top-p 0.98, temperature 0.6,
one trajectory set, one sample, a 256-token generation limit and 10 diffusion
steps. The package locks and complete model configs are in the reviewed cases.

Edge uses the native `examples/nav_samples.json` observation, including navigation
conditioning. Super uses sample 0 of `examples/validation_samples.json` and its
native six-camera, four-frame trajectory profile. The loaders decode the actual
PhysicalAI-AV images and vehicle histories. Input preparation runs before the
service clock; transfer of prepared tensors and the full trajectory request are
inside the diagnostic client clock. These three-request checks establish
execution and finite outputs; they are not throughput or driving-quality tests.

Super's optional camera-projection objects are disabled with
`include_calibration=False` when caching observations. Those objects are used by
visualization, outside the trajectory model input. Both recorded inputs retain
SHA-256 receipts. The adapter checks all checkpoint loading diagnostics and
stops its loopback service after the requests.

```bash
# Check actual gated files with the account already configured on the host.
python3 tools/check_serving_asset_access.py --models-root "$MODEL_ROOT" \
  --output "$WORK_ROOT/artifacts/access-recheck.json"
# First acquire the pinned sources and checkpoints using the initial smoke recipe.
# Then prepare the model environments and recorded inputs.
bash recipes/common/prepare_envs.sh "$WORK_ROOT"
bash recipes/driving/_shared/alpamayo/setup/prepare_alpamayo_input.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/_shared/alpamayo/setup/prepare_alpamayo_full.sh "$WORK_ROOT"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/alpamayo-full/bin/python" tools/prepare_alpamayo_full_inputs.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
bash recipes/common/run_serving_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT" alpamayo2-edge
# After Edge finishes, submit the same command with alpamayo-2-super.
```

Alpamayo 1.5 uses the publisher's four-camera, four-frame example. Its native
loader also reads the Cosmos-Reason2-8B processor and backbone configuration.
The pinned Cosmos snapshot is downloaded to the standard Hugging Face cache
before GPU allocation. After input preparation, use the same serving command
with `alpamayo-1.5`. All three Alpamayo cases retain separate source, checkpoint
and input hashes in the reviewed configurations.

## UniDriveVLA and OpenDriveVLA

Both models passed three WebSocket-adapter requests on one Instinct using real
nuScenes mini camera observations, CAN state and history. Both restore their
released checkpoints strictly and return finite six-step trajectories.
OpenDriveVLA exercises its complete learned vision tower on every request;
UniDriveVLA uses its native planning head. Neither check measures driving quality.

The [native preparation and serving recipe](../recipes/driving/native/README.md)
contains installation, source/checkpoint pins, real-data preparation, required
HIP/runtime fixes and sequential execution commands. Model-specific input profiles
are in [UniDriveVLA](../recipes/driving/unidrivevla/README.md) and
[OpenDriveVLA](../recipes/driving/opendrivevla/README.md).

## SmolVLA

The [native Zenoh recipe](../recipes/robotics/smolvla/README.md#native-zenoh-serving)
uses the real PickPlace observation,
strict trained-weight loading, the publisher server/client and saved processors.
Two native warmup calls precede three independent real-observation requests.
The camera subset and dataset coordinate convention are explicit in that recipe.

## Fine-tuning after serving

Use the upstream adaptation method for each model with an accepted serving
path. A bounded check must complete forward, backward and optimizer updates
with finite loss and gradients, save the adapted parameters and reload them
for inference. Models with unresolved checkpoint or input access remain blocked.
Pretraining is outside this project.

The [Octo recipe](../recipes/robotics/octo/README.md#bounded-fine-tuning-check)
contains the bounded adaptation command and acceptance checks.

The [GR00T DROID fine-tuning recipe](../recipes/robotics/groot/README.md#bounded-droid-fine-tuning)
also passed three native updates, save/reload checks and post-training inference.
