# Alpamayo 1.5

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket adapter smokes passed with the publisher recorded PhysicalAI-AV observation.

[Publisher repository](https://github.com/NVlabs/alpamayo1.5/tree/36aeb4c5938cbc2eb2aed33b22434773da4ab639)

## Source checkout

```bash
python3 -m policy_lab fetch alpamayo-1.5
python3 -m policy_lab fetch alpamayo-1.5 --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### Alpamayo 1.5

Checkpoint reference: [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B).

Inputs: Multi-camera history, ego history and navigation text. Outputs: Reasoning text and future trajectory.

Initial evaluation reference: PhysicalAI-AV inference notebook.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, native navigation-conditioned expert profile |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Use the supplied PhysicalAI-AV inference notebook. Keep trajectory sample count, guidance, reasoning generation settings and camera history explicit. The upstream README describes an SDPA fallback. Review the separate model and dataset access terms.

The [serving adapter](../_shared/alpamayo/serving/alpamayo_serve.py) uses the native trajectory sampler with four cameras and four frames from the provided example. Three requests returned finite 64-pose position and rotation trajectories. The native loader also needs Cosmos-Reason2-8B; its pinned revision is listed in the catalog. See [the recorded-input recipe](../../../docs/serving-smokes.md#alpamayo-models) for sampling parameters and execution commands.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.

## Bounded native navigation fine-tuning

The official `alpamayo1_5_sft` Stage-2 navigation example completed three GPU
updates on one Instinct. It starts from the released Alpamayo 1.5 checkpoint,
keeps the VLM frozen and trains 2,280,592,386 expert/projection parameters in BF16.
Stage-1 VLM adaptation is outside this check.

The model checkpoint is `nvidia/Alpamayo-1.5-10B` revision
`b12f967150b28ca76775aadc89a6dcc3140041bc`. The publisher's conversion tool
changes its configuration metadata to the Alpamayo R1 training format and
symlinks the unchanged weight files. Training imports `NVlabs/alpamayo` at
`f3198c2f6158e1158ae8cb4fc7d7716bd25085bb`, independently pinned from the
catalog's Alpamayo 1.5 inference checkout. The official recipe revision is
`f8528d43ed1433b9a4d09d547facfe371f1ed527`. Source pins are recorded in
[training-sources.lock.json](../../../configs/training-sources.lock.json).

The publisher's navigation JSON contains twenty annotated examples. Native
chunk filtering retains one in chunk 2868: clip
`b4a2c25d-7f1c-4446-856a-a1c862af9c16`, at 12 seconds, with navigation text
`Turn left in 13m`. PhysicalAI-AV revision
`33f9bf447ed3bcb7d545ce13f4226f824214fafb` supplies four cameras and four frames
per camera, sixteen ego-history poses and sixty-four future poses at 0.1-second
intervals. The collated input has 3,213 tokens and 11,520 image patches of 1,536
values. The same real example is repeated for the three-update execution check;
there is no held-out task evaluation.

The native trainer uses batch size one, accumulation one, configured LR `1e-4`,
BF16 mixed precision and GPU AdamW. Its native cosine-warmup schedule retains
minimum LR `1e-6`, with warmup set to zero for the bounded run. The observed LRs
at the three optimizer calls are `7.525e-5`, `2.575e-5` and `1e-6`.
The resolved trainer settings are retained in the
[accepted configuration](../../../configs/reviewed-smokes.json).
Attention uses the wrapper architecture's supported eager implementation.
DeepSpeed, CPU optimizer offload, gradient checkpointing and validation are off.
Data loading uses zero workers.

Each update had 409 finite populated GPU gradient tensors. Checked parameter
probes changed at every update, and all updated parameters remained finite.
A fresh model loaded the full saved checkpoint. All 1,166 logical state tensors
matched their saved shapes, dtypes and byte hashes. Native generation then
returned finite `[1,1,1,64,3]` positions and `[1,1,1,64,3,3]` rotations from
camera/ego history and the navigation text, with future labels excluded.
Sampling uses one trajectory set, one candidate, `top_p=0.98`, temperature `0.6`,
a 256-token generation bound and ten flow-matching integration steps.

### Prepare and run

Start with the [shared ROCm base and storage setup](../../../docs/smoke-recipes.md)
and refresh `$WORK_ROOT/project`. Run source, installation, acquisition and
input preparation in bounded CPU allocations:

```bash
python3.12 -m policy_lab fetch alpamayo-1.5 --storage-root "$WORK_ROOT" --execute
python3.12 tools/prepare_alpamayo_training_source.py --work-root "$WORK_ROOT"
bash recipes/driving/alpamayo-1.5/finetuning/prepare_alpamayo15_finetune.sh "$WORK_ROOT"
bash recipes/driving/alpamayo-1.5/finetuning/prepare_alpamayo15_training_assets.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/alpamayo-1.5/finetuning/prepare_alpamayo15_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for any previous GPU workload before submission.
bash recipes/driving/alpamayo-1.5/finetuning/run_alpamayo15_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

Preparation also pins the Cosmos-Reason2 tokenizer/processor assets at
`a9fae2cf89dc64db96b12860417f0eb403013bb9`. Backbone weights come from the full
released Alpamayo checkpoint. The native training environment uses ROCm Torch
2.14.1 and Transformers 4.57.1; its
[package freeze](../../../configs/environments/alpamayo15-finetune-instinct.txt)
records the tested dependencies.

### Checkpoint handling

The released 1.5 checkpoint omits seven fixed buffers expected by the training
backend: three Fourier frequency tables and four action normalization scalars.
The wrapper permits only those missing names. It builds the frequency tables
with the native `FourierEncoderV2` and restores normalization scalars from the
published action-space config. Any missing learned weight stops the run.

The final checkpoint includes all seven buffers, as well as the tokenizer and
processor. BF16 reloading casts persistent buffers; the wrapper restores their
saved FP32 dtypes before the full exact comparison. It releases the completed
training model to `meta` before loading the fresh instance. Optimizer-state resume,
convergence, task quality and steady-state throughput are not evaluated.

## Recorded example image

![Recorded native camera input](evidence/recorded-input.png)

A camera frame from the exact prepared input used by the reviewed inference
path. This is a recorded input, not a predicted future. The [capture record](evidence/recorded-input.json)
retains the input and image hashes. Existing model and dataset terms apply.
