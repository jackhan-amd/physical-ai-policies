# Octo

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket adapter smokes passed with the publisher checkpoint example batch.

[Publisher repository](https://github.com/octo-models/octo/tree/241fb3514b7c40957a86d869fecb7c7fc353f540)

## Source checkout

```bash
python3 -m policy_lab fetch octo
python3 -m policy_lab fetch octo --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### Octo

Checkpoint reference: [rail-berkeley/octo-base-1.5](https://huggingface.co/rail-berkeley/octo-base-1.5).

Inputs: Observation history and task conditioning. Outputs: Robot action chunk.

Initial evaluation reference: Publisher inference example; matching robot configuration.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

This is a JAX policy baseline. Review the pinned JAX/Flax stack against the selected ROCm runtime before installation. Preserve temporal observation masks and action normalization from the publisher example.

The [Octo adapter](serving/octo_serve.py) uses the native model with the pinned OpenPI transport. See [the reviewed environment and execution command](../../../docs/serving-smokes.md#octo).

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded fine-tuning check

The fine-tuning integration follows the pinned publisher example
`examples/02_finetune_new_observation_action.py`. It uses the released Octo
checkpoint and the example's RLDS ALOHA cube dataset. The example removes the
wrist camera, adds proprioception and replaces the action head with a
50-step, 14-dimensional L1 head. Shared pretrained parameters are retained.
Adaptation starts from those released weights.

The bounded runner uses batch size 1, shuffle buffer 128 and three optimizer
updates. It preserves the example's AdamW optimizer and schedule: a 100-step
warmup from zero to `3e-5`, followed by a constant rate. The transformer is
not frozen. Dataset shuffling uses seed 42; the native training state uses
seed 1234. TensorFlow loads data on the CPU; JAX performs model computation
on one ROCm GPU. Restored NumPy parameters are explicitly transferred to
that GPU before validation.

```bash
# First prepare the checkpoint and environment described in the serving recipe.
python3 tools/prepare_octo_finetune_assets.py \
  --work-root "$WORK_ROOT" --data-root "$DATA_ROOT"
bash recipes/robotics/octo/finetuning/run_octo_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The [bounded runner](finetuning/octo_finetune_smoke.py) checks finite loss, gradients,
updated parameters and actions; a parameter change; and matching outputs
after checkpoint save and reload. Checkpoints stay in configured model
storage. Three updates establish an execution path and do not measure
convergence, task success or training throughput. All checks passed on one Instinct with the
[reviewed configuration](../../../configs/reviewed-smokes.json).

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
