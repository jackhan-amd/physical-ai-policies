# AutoVLA

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket adapter smokes passed with recorded driving inputs.

[Publisher repository](https://github.com/ucla-mobility/AutoVLA/tree/ba34eed74ce6729e7986592d0e66cbaca397b4fa)

## Source checkout

```bash
python3 -m policy_lab fetch autovla
python3 -m policy_lab fetch autovla --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### AutoVLA

Checkpoint reference: [Zewei-Zhou/AutoVLA](https://huggingface.co/Zewei-Zhou/AutoVLA).

Inputs: Driving observations and task context. Outputs: Planning trajectory with optional reasoning.

Initial evaluation reference: Released NAVSIM checkpoint and evaluation script.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| WebSocket adapter | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS, native trajectory-only SFT |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Begin with the released NAVSIM checkpoint and publisher evaluation script. The repository describes additional datasets, but a checkpoint must match the chosen task. Compare trajectory-only and reasoning modes only where supported by that checkpoint; retain action codebook and decoding settings.

The [autovla adapter](serving/autovla_serve.py) runs native policy inference through the pinned OpenPI transport. See [the serving recipes](../../../docs/serving-smokes.md) for the recorded input, software versions and execution command.

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.

## Bounded native No-CoT fine-tuning

AutoVLA's native SFT path completed three GPU updates from the released
`AutoVLA_PDMS_89.ckpt` on one Instinct. The checkpoint revision is
`a7d7ba3ed7529b248d2694c2defa31b35208340f`. The Qwen2.5-VL-3B constructor and
tokenizer use revision `66285546d2b821cf421d4f5eb2576359d3770cd3`; all 825 released
policy state tensors then load with matching keys and values after native dtype
conversion. The publisher action codebook remains unchanged.

The workload follows the publisher's `use_cot=false` option, which learns the
trajectory without chain-of-thought labels. Native No-CoT preprocessing reads
one recorded scene from OpenScene-mini revision
`a76f840b65e972bc45e56c2adced897498e9a026`, log
`2021.06.09.14.58.55_veh-35_01894_02311`. The native target builder derives ten
future positions at 0.5-second intervals and tokenizes them with the released
codebook. The training input uses three camera views with four history frames
each. Its collated batch has 970 tokens, 2,880 video patches of 1,176 values,
`[1,10,2]` future positions and `[1,1,10]` action-token targets.

The native model, SFT dataset, collator, loss and optimizer remain in use. The
wrapper selects one GPU, batch size one, accumulation one and three updates,
with validation disabled. Native AdamW has base LR `2e-5`, weight decay `0.01`,
betas `(0.9,0.999)` and epsilon `1e-8`. Its 500-step warmup is retained;
actual LRs at the three optimizer calls are `1e-6`, `1.038e-6` and `1.076e-6`.
Gradient clipping uses the launcher's value limit `1.0`. BF16 parameters and BF16
mixed precision are used. The vision backbone is frozen, leaving 3,089,577,984
trainable parameters. Native gradient checkpointing remains active.

Each update had 434 finite populated GPU gradient tensors. Checked weight
probes changed at every update, and all updated parameters remained finite.
The native Lightning checkpoint was reloaded into the same model after an
explicit trainable-parameter perturbation. All 825 saved state tensors matched
exactly after reload. Native generation then returned a finite `[10,3]`
trajectory. Its input is limited to camera history, velocity, acceleration,
route command and the sensor root; future targets and unused trajectory fields
are excluded. Native action-token decoding runs after GPU model generation.

### Prepare and run

Start with the [storage and ROCm base setup](../../../docs/smoke-recipes.md) and
refresh `$WORK_ROOT/project`. Run installation and data preparation in bounded
CPU allocations:

```bash
python3.12 -m policy_lab fetch autovla --storage-root "$WORK_ROOT" --execute
bash recipes/driving/_shared/navsim/setup/prepare_navsim.sh "$WORK_ROOT"
bash recipes/driving/autovla/finetuning/prepare_autovla_training_assets.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
bash recipes/driving/autovla/finetuning/prepare_autovla_training_input.sh \
  "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
# Inspect allocations and wait for any previous GPU workload before submission.
bash recipes/driving/autovla/finetuning/run_autovla_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The asset helper acquires pinned model/data files, extracts the recorded log and
checks the official map archive. The preprocessing wrapper executes the native
No-CoT serializer without importing its unused Waymo stack, then builds a real
SFT batch. It keeps the complete recorded future trajectory as the training
target. Inference uses a separate, explicit observation-field selection.

The GPU wrapper calls `tools/run_sft.py` with a generated native config under
`$WORK_ROOT/fixtures/autovla-training`. It replaces the launcher's multi-GPU FSDP
strategy with native Lightning's one-device strategy and bounds the actual
Trainer at three steps. After Lightning tears down training, the wrapper moves
the restored model back to the GPU before inference. The
[environment freeze](../../../configs/environments/navsim-instinct.txt) records the
tested ROCm Torch 2.14.1, Transformers 4.49.0 and Lightning 2.4.0 environment.

The [accepted configuration](../../../configs/reviewed-smokes.json) contains input
hashes, source/codebook pins, native generation settings and acceptance checks.
This one-scene smoke does not establish convergence, task quality or sustained
throughput. GRPO, reasoning-label adaptation and optimizer-state resume are
outside the measured path.
