# SimLingo

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket adapter smokes passed with recorded driving inputs.

[Publisher repository](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684)

## Source checkout

```bash
python3 -m policy_lab fetch simlingo
python3 -m policy_lab fetch simlingo --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### SimLingo

Checkpoint reference: [RenzKa/simlingo](https://huggingface.co/RenzKa/simlingo).

Inputs: Camera observation and driving context. Outputs: Driving actions and language outputs.

Initial evaluation reference: CARLA 0.9.15 / Bench2Drive.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, recorded driving supervision only |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Use the released checkpoint and publisher agent. The reference closed-loop stack uses CARLA 0.9.15 and Bench2Drive. Validate policy inference separately from simulator rendering, then record both sides of the closed-loop configuration.

The [simlingo adapter](serving/simlingo_serve.py) runs native policy inference through the pinned OpenPI transport. See [the serving recipes](../../../docs/serving-smokes.md) for the recorded input, software versions and execution command.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded driving fine-tuning

The native SimLingo trainer completed three updates from the released checkpoint
on one Instinct. The dataset is the publisher's recorded route
`Town10_Rep0_Town10HD_Scenario4_28_route0_01_12_02_13_38` at dataset revision
`796abab62acaddb6183d0d01c9b43a622c5c58c8`. Native `Data_Driving` filtering
produces 26 valid driving samples; its weighted epoch sampler makes 52 draws.
The smoke stops after three optimizer updates.

Training rebuilds complete `DrivingExample` batches with the native dataset and
collator. It preserves the teacher-forcing prompt and recorded waypoint/route
labels. The earlier serving fixture contains an inference prompt and is used
only for the final inference check. VQA, commentary, dreamer data and image
augmentation are disabled. There is no held-out evaluation in this subset.

The native input camera tensor is `[1,1,2,3,448,448]`; the published configuration
uses history length one and its own image-patch preprocessing. The model predicts
ten 2D waypoints and twenty 2D route points. The effective data configuration
retains `pred_len=11`, `num_route_points=20` and the native route/command settings.

All 327,531,648 trainable parameters use FP32 weights with BF16 mixed precision.
Batch size is one. Native AdamW has configured LR `3e-5`, weight decay `0.1` and
betas `(0.9, 0.999)`; `OneCycleLR` also controls Adam's first-moment coefficient.
The native schedule uses `max_lr=3e-5`, `pct_start=0.05` and the actual three-step
trainer budget. Gradient norm clipping remains at the launcher's `0.3`. Every
update had 698 finite populated GPU gradient tensors, and checked weight probes
changed at each update.

All 992 released state tensors loaded with matching keys and values after the
native dtype conversion. A full Lightning checkpoint was saved and reloaded into
the same model after an explicit parameter perturbation. Reload restored that
parameter and every saved state tensor exactly. The model then returned finite
`[1,10,2]` waypoints and `[1,20,2]` route points on the previously reviewed real
observation with its inference-only prompt.

### Prepare and run

Start with the [storage setup](../../../docs/smoke-recipes.md#storage), refresh
`$WORK_ROOT/project`, and run preparation in bounded CPU allocations:

```bash
python3.12 -m policy_lab fetch simlingo --storage-root "$WORK_ROOT" --execute
bash recipes/driving/simlingo/setup/prepare_simlingo.sh "$WORK_ROOT"
python3.12 tools/prepare_python310.py \
  --work-root "$WORK_ROOT" --upgrade-environment simlingo310
bash recipes/driving/simlingo/finetuning/prepare_simlingo_finetune.sh "$WORK_ROOT"
export LD_LIBRARY_PATH="$WORK_ROOT/runtimes/python310-20251120/python/lib:$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/envs/simlingo-training310/bin/python" tools/prepare_driving_serving_assets.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT" \
  --only simlingo --only internvl2-1b
python3.12 tools/prepare_recorded_driving_case.py \
  --work-root "$WORK_ROOT" --data-root "$DATA_ROOT" --only simlingo
# Prepare the separate inference observation for the checkpoint-reload check.
"$WORK_ROOT/envs/simlingo-training310/bin/python" recipes/driving/simlingo/setup/prepare_simlingo_input.py \
  --work-root "$WORK_ROOT" --models-root "$MODEL_ROOT" --data-root "$DATA_ROOT"
bash recipes/driving/simlingo/finetuning/prepare_simlingo_finetune_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for previous GPU cases before submission.
bash recipes/driving/simlingo/finetuning/run_simlingo_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The source helper stages symlinks under `WORK_ROOT/fixtures/simlingo` to match the
publisher dataset's relative layout. The GPU wrapper keeps that working directory
while recording Git metadata from the actual source checkout. Model paths point
to pinned local assets; the data module retains its expected InternVL identifier
for preprocessing dispatch.

### Tested bounds and compatibility settings

The native GPU launcher comments out `cfg.max_steps`. The wrapper therefore sets
`max_steps=3` on the actual Lightning Trainer. It disables validation and the
optional visualization callback for the update check. The native dataset,
collator, model loss, optimizer and scheduler remain in use. W&B network logging
is disabled.

A separate training environment adds the publisher checkpoint utilities without
changing the reviewed serving environment. It uses ROCm Torch 2.5.0,
Torchvision 0.20.0, Transformers 4.40.1 and Lightning 2.4.0 on Python 3.10.19.
DeepSpeed is installed for the imported utilities; the active one-GPU strategy
is not DeepSpeed. After Lightning tears down the training strategy, the wrapper
restores GPU placement before reloaded inference.

The [reviewed configuration](../../../configs/reviewed-smokes.json) and
[training package lock](../../../configs/environments/simlingo-finetune-instinct.txt)
record the tested settings. This covers three driving-only updates and weights
reload. VQA/commentary adaptation, convergence, held-out driving quality,
optimizer-state resume and training throughput were not evaluated.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
