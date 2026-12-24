# Alpamayo 2 Super

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket adapter smokes passed with recorded PhysicalAI-AV observations.

[Publisher repository](https://github.com/NVlabs/alpamayo2/tree/59776920bbd981f2c989213bba5ee8594e71ed1d)

## Source checkout

```bash
python3 -m policy_lab fetch alpamayo-2-super
python3 -m policy_lab fetch alpamayo-2-super --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### Alpamayo 2 Super

Checkpoint reference: [nvidia/Alpamayo2-Super](https://huggingface.co/nvidia/Alpamayo2-Super).

Inputs: Multi-camera history, ego history and text. Outputs: Reasoning text and future trajectory.

Initial evaluation reference: PhysicalAI-AV validation manifest and native expert.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, native Stage-2 expert-only profile |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Use the supplied validation_samples.json manifest and inference_smoke entry point, including the trained trajectory expert. Text generation alone does not exercise the full model. Record whether expert graph replay is enabled and separate one-GPU inference from multi-GPU guidance examples.

The [bounded serving adapter](../_shared/alpamayo/serving/alpamayo_serve.py) exercises the native trajectory API with the released checkpoint. See [recorded-input serving](../../../docs/serving-smokes.md#alpamayo-models) for preparation commands, sampling parameters and scope.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.

## Bounded native expert fine-tuning

The official `sft_stage2_single_node_debug` example completed three optimizer
updates on one Instinct. Its released VLM stays frozen; the trajectory expert has
2,417,222,658 trainable BF16 parameters. This check starts directly from the
released checkpoint and does not run Stage 1.

The training backend is `NVlabs/alpamayo2` at
`9596749e33552468f3ae70da8c237bdd0401e59a`, as pinned by the official training
recipe's lockfile. It has its own external checkout under
`$WORK_ROOT/sources/alpamayo2-super-training`. The catalog's inference checkout
uses a different revision and remains separate. Both pins are recorded in the
[source locks](../../../configs/training-sources.lock.json) and accepted configuration.

Training uses `nvidia/Alpamayo2-Super` revision
`42485540dd2c60e0784505401b6dac3bede4a06a` and PhysicalAI-AV revision
`33f9bf447ed3bcb7d545ce13f4226f824214fafb`. The provided one-camera, one-frame
profile reads chunk 0, containing 100 clips, with 16 history poses and 64 future
poses at 0.1-second intervals. Its first collated sample has 398 tokens and
720 image patches of 1,536 values. Recorded egomotion supplies the targets.

Native fused AdamW and all model computation run on the GPU. The bounded profile
uses batch size one, accumulation one, LR `4e-4`, weight decay `0.1`, betas
`(0.9, 0.95)`, epsilon `1e-8` and gradient norm clipping at `1.0`.
The native cosine schedule retains its minimum LR ratio `0.01`; warmup is set to
zero for the three-update check. Applied LRs were `4e-4`, `3.01e-4` and `1.03e-4`.
DeepSpeed and CPU optimizer offload are disabled; gradient checkpointing is off.
Attention uses native PyTorch SDPA. There is no validation or convergence claim.

Each update produced 717 finite populated GPU gradient tensors. Checked weight
probes changed on every update, and all updated parameters remained finite.
The full saved model was loaded into a fresh native instance. All 1,782 logical
state tensors matched in shape, dtype and byte hash, including persistent buffers.
The reloaded model then produced finite `[1,1,1,64,3]` positions and
`[1,1,1,64,3,3]` rotations from the native generation-mode input, with current image
and ego history only. Future labels are excluded. Sampling uses one trajectory,
one set, `top_p=0.98`, temperature `0.6`, at most 256 generated tokens and ten
flow-matching integration steps.

### Prepare and run

Start with the [shared ROCm base and storage setup](../../../docs/smoke-recipes.md).
Refresh `$WORK_ROOT/project` from this repository. Run installation, downloads
and input preparation in bounded CPU allocations:

```bash
python3.12 tools/prepare_alpamayo_training_source.py --work-root "$WORK_ROOT"
bash recipes/driving/alpamayo-2-super/finetuning/prepare_alpamayo_super_finetune.sh "$WORK_ROOT"
bash recipes/driving/alpamayo-2-super/finetuning/prepare_alpamayo_super_training_assets.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/alpamayo-2-super/finetuning/prepare_alpamayo_super_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for any previous GPU workload before submission.
bash recipes/driving/alpamayo-2-super/finetuning/run_alpamayo_super_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The environment uses ROCm Torch 2.14.1, Transformers 4.57.1 and the pinned native
training packages. Its [package freeze](../../../configs/environments/alpamayo-super-finetune-instinct.txt)
records the tested versions. Payloads stay in configured external storage.

### Checkpoint handling

The native Trainer has no processing class attached, so the wrapper explicitly
saves the real collator processor and model tokenizer beside the full weights.
Training materializes three Fourier frequency buffers as FP32. A BF16 model
reload casts those buffers; the wrapper restores their original tensors directly
from the saved checkpoint before the complete hash comparison. No parameter or
buffer comparison uses a numerical tolerance.

To fit an independent reload, the wrapper releases the completed training model
to `meta` and clears its optimizer state before loading the new instance.
Optimizer-state resume is not tested. The observed allocator peak before the
fresh reload was 90,438,772,736 bytes, including audit allocations, with
101,116,104,704 bytes reported available on this device. This is a bounded-run
memory observation, not a steady-state training benchmark.

The [accepted configuration](../../../configs/reviewed-smokes.json) records the
resolved model/trainer settings, input hashes and required compatibility settings.
Task quality, Stage-1 adaptation and sustained throughput remain unmeasured.

## Recorded example image

![Recorded native camera input](evidence/recorded-input.png)

A camera frame from the exact prepared input used by the reviewed inference
path. This is a recorded input, not a predicted future. The [capture record](evidence/recorded-input.json)
retains the input and image hashes. Existing model and dataset terms apply.
