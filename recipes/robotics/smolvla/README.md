# LeRobot / SmolVLA

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: SmolVLA inference, native Zenoh serving and a three-update fine-tuning
smoke passed on one
Instinct with the [reviewed configuration](../../../configs/reviewed-smokes.json).

[Publisher repository](https://github.com/huggingface/lerobot/tree/aa0428e97b1cb2e31e4a5215d93f6972fab59cee)

## Source checkout

```bash
python3 -m policy_lab fetch smolvla
python3 -m policy_lab fetch smolvla --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### SmolVLA

Checkpoint reference: [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base).

Inputs: Images, robot state and language instruction. Outputs: Robot action chunk.

Initial evaluation reference: LeRobot observation and rollout examples.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS: finite action chunk [1, 50, 6] |
| Native Zenoh serving | SMOKE_PASS: three finite 50×6 canonical action chunks |
| Fine-tuning from released weights | SMOKE_PASS: finite gradients, changed parameters, save/reload and inference |

The fine-tuning smoke uses episode 0, frame 0 of the publisher PickPlace dataset,
batch one and three updates. It checks execution, not convergence or task success.
Follow the [project scope](../../../docs/project-scope.md).

## Integration work

LeRobot is the implementation framework; SmolVLA is the validated policy in this recipe. Keep robot modality configuration, normalization and action chunk length tied to the checkpoint. Other LeRobot policies can be registered separately.

Run [smolvla_smoke.py](inference/smolvla_smoke.py) using the
[Instinct smoke instructions](../../../docs/smoke-recipes.md). The working case
explicitly selects `torch.backends.cuda.preferred_blas_library("cublas")`, which
prefers hipBLAS/rocBLAS on this ROCm build. This avoids the observed CPU-side
hipBLASLt Tensile search in backward. The API retains CUDA names on ROCm;
the adapter asserts HIP, Instinct and gfx942 before model execution.

See the [PyTorch BLAS backend reference](https://docs.pytorch.org/docs/stable/backends)
for backend selection. Further throughput and quality evaluations remain separate.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Native Zenoh serving

The [serving smoke](serving/smolvla_serve.py) runs the publisher's `lerobot_policy_server`
with its `PolicyRunner`, saved processors and native `RemoteClient`. It loads the
trained checkpoint strictly, completes two native warmup calls and exchanges
three requests using episode 0, frame 0 of the recorded PickPlace dataset.
Each request returns 50 finite six-dimensional canonical actions. The client
resets the native session between requests and closes before server shutdown.
All five model calls produce GPU tensors on the single visible Instinct.

The recorded top and wrist RGB images map to `camera1` and `camera2` before
transport. Raw images are 480×640 RGB; native preprocessing performs resizing
and normalization. The native SmolVLA camera-subset contract allows `camera3`
to be omitted. No third image is fabricated. The server contract preserves the
six `main_*` component names and order in the recorded data. Its semantics label
identifies that dataset convention; physical angle or gripper units are not
inferred from missing metadata. No robot is actuated.

The native loader retains BF16 and FP32 parameter groups. Effective policy and
server settings, seed 42, dataset revision and exact feature hashes are in the
`smolvla-instinct-native-zenoh` reviewed case. The launcher selects hipBLAS/rocBLAS
and uses a free loopback port, leaving existing services untouched. The optional
language-generation service is disabled; the recorded task instruction still
conditions the action model.

Prepare the [initial SmolVLA environment, checkpoint and PickPlace data](../../../docs/smoke-recipes.md)
first, then refresh `$WORK_ROOT/project` from this checkout:

```bash
bash recipes/robotics/smolvla/serving/prepare_smolvla_serving.sh "$WORK_ROOT"
# Wait for any other GPU job to finish and inspect allocations.
bash recipes/robotics/smolvla/serving/run_smolvla_serving.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

This checks native transport, admission, real-observation inference, session
reset and cleanup. It does not measure robot success, control-loop performance
or steady-state throughput. [The serving package lock](../../../configs/environments/smolvla-serving-instinct.txt)
records Zenoh 1.10.0 and the isolated model environment.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
