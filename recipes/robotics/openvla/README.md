# OpenVLA

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and HTTP serving passed with the publisher fixture; native LoRA fine-tuning passed on recorded LIBERO data.

[Publisher repository](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9)

## Source checkout

```bash
python3 -m policy_lab fetch openvla
python3 -m policy_lab fetch openvla --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### OpenVLA

Checkpoint reference: [openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b).

Inputs: Image and language instruction. Outputs: Robot action.

Initial evaluation reference: Recorded observation inference; task-specific robot evaluation.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS, synthetic input |
| HTTP serving | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, native LoRA on recorded LIBERO |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Use the publisher inference example and matching action normalization statistics. A general checkpoint and a task-finetuned checkpoint answer different questions. Review the Llama backbone terms as well as the source license.

The [serving adapter](serving/openvla_serve.py) retains the pinned upstream REST handler
and sends its documented zero-image request three times. It loads the released
checkpoint once and checks seven finite action values per response. This is a
synthetic contract check; task success and throughput have not been measured.

Use eager attention with the [isolated environment setup](setup/prepare_openvla.sh).
The checkpoint's action method appends token `29871` without extending the
attention mask. The adapter appends both before calling that method, preserving
its intended token sequence. Normalization comes from the checkpoint's
`bridge_orig` statistics.

See [serving setup and commands](../../../docs/serving-smokes.md#openvla).

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded LIBERO LoRA fine-tuning

The publisher `vla-scripts/finetune.py` completed three LoRA updates from the
released OpenVLA-7B checkpoint on one Instinct. The input is the publisher's
LIBERO-spatial RLDS suite from
`openvla/modified_libero_rlds@6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551`:
432 episodes and 52,970 transitions. The unchanged loader computes its native
BOUNDS_Q99 action statistics over all records, trains from `train[:95%]` and
leaves the gripper outside percentile normalization. Held-out evaluation was
not run.

Training uses one recorded RGB image and its task instruction to predict seven
action tokens plus the stop token. The same image passes through the native
DINOv2 and SigLIP transforms, producing a 1×6×224×224 batch. These six channels
represent two backbone transforms of one camera view. Proprioception is not an
input to this path. Image augmentation is disabled; the native shuffle buffer
is bounded at 32.

LoRA targets `all-linear` with rank 32, alpha 16, zero dropout and Gaussian
initialization. There are 110,828,288 trainable parameters. The native model
and adapter parameters use BF16; no quantization is active. Batch size and
accumulation are one, seed is 42, and native AdamW uses constant LR `5e-4`,
betas `(0.9, 0.999)`, epsilon `1e-8` and weight decay `0.01`.

The native loop counts from zero. `max_steps=2` therefore runs updates at
indices 0, 1 and 2. `save_steps=2` saves the adapter and the publisher's merged
model after the third update. All 852 populated gradient tensors and updated
weights remained finite on GPU. Parameter changes were observed at each update.
The saved adapter was loaded onto a fresh released base; all 879 saved tensors,
including the native PEFT embedding additions, matched. Native action inference
on the first real RGB observation and recorded instruction returned seven finite
values using the newly computed LIBERO statistics. Future action targets were
excluded from that inference input.

### Prepare and run

The fine-tuning environment uses Python 3.10.19 to preserve the publisher's
TensorFlow 2.15 data stack, including TensorFlow Addons. It has its own ROCm
Torch 2.5.1 and Torchvision 0.20.1 installation. TensorFlow handles CPU data
loading and normalization with GPU devices explicitly disabled. Model forward,
backward and AdamW operations use the asserted HIP GPU.

Set the [storage variables](../../../docs/smoke-recipes.md#storage) and refresh
`$WORK_ROOT/project` from this checkout. Run preparation in a bounded CPU
allocation with the software versions available:

```bash
python3.12 -m policy_lab fetch openvla --storage-root "$WORK_ROOT" --execute
bash recipes/robotics/openvla/finetuning/prepare_openvla_finetune.sh "$WORK_ROOT"
export LD_LIBRARY_PATH="$WORK_ROOT/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export HF_HOME="$MODEL_ROOT/huggingface" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
"$WORK_ROOT/envs/openvla-training310/bin/python" tools/catalog_asset_inventory.py \
  --catalog configs/models.json --models-root "$MODEL_ROOT" \
  --output "$WORK_ROOT/artifacts/training-asset-inventory.json"
"$WORK_ROOT/envs/openvla-training310/bin/python" tools/fetch_model_snapshot.py \
  --inventory "$WORK_ROOT/artifacts/training-asset-inventory.json" \
  --models-root "$MODEL_ROOT" --model openvla \
  --output "$WORK_ROOT/artifacts/openvla-checkpoint.json"
"$WORK_ROOT/envs/openvla-training310/bin/python" tools/prepare_openvla_finetune_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
bash recipes/robotics/openvla/finetuning/prepare_openvla_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for previous GPU cases before submission.
bash recipes/robotics/openvla/finetuning/run_openvla_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The checkpoint acquisition tool needs the Python environment described in
[the smoke recipes](../../../docs/smoke-recipes.md). The source and dlimp fork are
pinned independently; the recipe replaces only the publisher CUDA Torch pins
with the tested ROCm pair. W&B network logging is disabled. Model/data payloads
and saved checkpoints stay in configured persistent storage.

The [reviewed configuration](../../../configs/reviewed-smokes.json) and
[package lock](../../../configs/environments/openvla-finetune-instinct.txt) record
the tested settings. Three updates establish execution and adapter reload.
They do not establish convergence, task success, optimizer-state resume or
steady-state training throughput.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
