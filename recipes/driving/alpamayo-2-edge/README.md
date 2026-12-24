# Alpamayo 2 Edge

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct recorded-input serving and native joint fine-tuning smokes passed. Their camera and prompt profiles are documented separately.

[Publisher repository](https://github.com/NVlabs/alpamayo2-edge/tree/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e)

## Source checkout

```bash
python3 -m policy_lab fetch alpamayo-2-edge
python3 -m policy_lab fetch alpamayo-2-edge --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### Alpamayo 2 Edge

Checkpoint reference: [nvidia/Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge).

Inputs: Multi-camera history, ego history and navigation text. Outputs: Reasoning text and future ego poses.

Initial evaluation reference: PhysicalAI-AV navigation manifest.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket serving | SMOKE_PASS |
| Joint fine-tuning | SMOKE_PASS, supplied one-camera debug profile |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | NOT_REVIEWED |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

The [fixture adapter](../_shared/alpamayo/inference/alpamayo_fixture_smoke.py) executes the unmodified
`raw_sample()` function from the pinned publisher's `tests/test_inputs.py`.
It loads the released checkpoint through the native strict loader, prepares
the input and runs the native trajectory generation API. The fixture has blank
images and stationary pose history. No restricted dataset is accessed.
See the [reviewed configuration](../../../configs/reviewed-smokes.json) for the
64-pose shape check, sampling settings and explicit scope. This pass does not
measure driving quality or representative throughput.

## Integration work

Use the supplied navigation manifest, six-camera input schedule, ego history and navigation text. The reference path defaults to PyTorch SDPA; this alone does not validate ROCm. Record reasoning tokens and complete trajectory latency. Model and PhysicalAI-AV dataset access have separate terms.

The [smoke adapter](../_shared/alpamayo/inference/alpamayo_smoke.py) calls the publisher navigation CLI with
one trajectory candidate and SDPA, using its supplied navigation manifest.
The input preparation helper uses the native PhysicalAI-AV loader and stores
the decoded sample under persistent data storage. The adapter checks its hash
before replay, so GPU allocation does not wait for dataset downloads.

The [serving adapter](../_shared/alpamayo/serving/alpamayo_serve.py) replays the actual navigation observation
through the native sampler. Three requests passed with finite positions and
rotations. See [recorded-input serving](../../../docs/serving-smokes.md#alpamayo-models)
for package versions, sampling parameters and execution commands.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded native joint fine-tuning

The official `alpamayo-recipes` trainer completed three updates on one Instinct
using `sft_joint_single_node_debug`. This supplied example uses one front-wide
camera and one frame. Its trajectory-only prompt trains discrete future-trajectory
tokens and the continuous trajectory expert together. The expert conditions on
a detached VLM cache. Navigation text and CoT supervision are outside this check;
the profile differs from the recorded navigation serving case above.

The training dataset is PAI chunk 0 at revision
`33f9bf447ed3bcb7d545ce13f4226f824214fafb`, containing 100 driving clips.
Native preprocessing reads the camera image, 20 ego-history poses and 64 future
poses at 0.1-second intervals. The supplied dataset and collator perform the
keyframe sampling, image resizing, trajectory fitting, tokenization and masks.
The CPU preflight produced 423 input tokens and 720 image patches for its real
sample. Calibration input is disabled, as in the debug example.

The released checkpoint loads with `require_complete_weights=True`. All
2,651,163,378 trainable parameters use FP32 weights with BF16 mixed precision.
Batch size and accumulation are one, and seed is 42. Native fused AdamW uses
base LR `3.5e-6`, betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay `0.1` and
gradient norm limit `1.0`. Vision/projector LR multipliers are `0.1`; the expert
multiplier is `4.0`. The native cosine schedule has zero warmup and minimum LR
ratio `0.01`. Attention uses SDPA. DeepSpeed, gradient checkpointing and compilation
are disabled in this supplied single-node profile.

All 907 populated gradient tensors were finite on GPU, and checked weight
probes changed at every update. Both VLM trajectory-token CE and expert diffusion
loss were finite. The native `others_ce` field stayed zero because this task has
no other assistant-text targets.

The saved full checkpoint was loaded into a fresh native model with complete
weight validation. All 907 saved state tensors matched. Native generation-mode
preprocessing then supplied a real current image and ego history; future labels
and future target tokens were excluded. The native anchored sampler returned
finite 64-pose positions and rotations with one candidate and ten diffusion steps.
Its output shapes were `[1,1,1,64,3]` and `[1,1,1,64,3,3]`. This samples the
trajectory expert without generating reasoning text.

### Prepare and run

Start with the [shared ROCm base and Edge inference environment](../../../docs/smoke-recipes.md).
Keep model/data payloads in persistent storage and source/environments/logs in
disposable `WORK_ROOT`. The training recipe layers its own packages over that
reviewed model environment and keeps the inference environment unchanged.
The separate training checkout is pinned in
[training-sources.lock.json](../../../configs/training-sources.lock.json).

Run source, environment, asset and input preparation in bounded CPU allocations:

```bash
python3.12 -m policy_lab fetch alpamayo-2-edge --storage-root "$WORK_ROOT" --execute
python3.12 tools/prepare_alpamayo_training_source.py --work-root "$WORK_ROOT"
bash recipes/driving/alpamayo-2-edge/finetuning/prepare_alpamayo_edge_finetune.sh "$WORK_ROOT"
bash recipes/driving/alpamayo-2-edge/finetuning/prepare_alpamayo_edge_training_assets.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/alpamayo-2-edge/finetuning/prepare_alpamayo_edge_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for previous GPU cases before submission.
bash recipes/driving/alpamayo-2-edge/finetuning/run_alpamayo_edge_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The asset script acquires the exact model revision, then calls the unchanged
publisher PAI downloader for the matching data revision. The GPU wrapper calls
`alpamayo2edge_sft.train_hf.train`, retaining the publisher model, dataset,
collator, objectives and optimizer. W&B network logging is disabled. The three-step
bound and final checkpoint audit are explicit in the wrapper.

The [reviewed configuration](../../../configs/reviewed-smokes.json) and
[package lock](../../../configs/environments/alpamayo-edge-finetune-instinct.txt)
record the final working settings. This check covers joint trajectory-only
adaptation and fresh weights reload. Convergence, held-out driving quality,
full-camera navigation/CoT adaptation, optimizer-state resume and training
throughput were not evaluated.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.

## Recorded example image

![Recorded native camera input](evidence/recorded-input.png)

A camera frame from the exact prepared input used by the reviewed inference
path. This is a recorded input, not a predicted future. The [capture record](evidence/recorded-input.json)
retains the input and image hashes. Existing model and dataset terms apply.
