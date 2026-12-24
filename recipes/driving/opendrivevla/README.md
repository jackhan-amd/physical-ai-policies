# OpenDriveVLA

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference and WebSocket-adapter serving smokes passed using
recorded nuScenes observations. Reconstructed supervised fine-tuning also passed
three optimizer updates, full weights reload and trajectory inference.

[Publisher source](https://github.com/DriveVLA/OpenDriveVLA/tree/10e8095bc618d508cb70cca37b6956ac4db6e9f3). Checkpoint revisions, native input hashes, effective
model settings and package locks are in the
[reviewed configurations](../../../configs/reviewed-smokes.json).

## Tested workload

The released 0.5B-named checkpoint restores both the language model and UniAD
vision tower, with no missing, unexpected or mismatched weights. The native
`LlavaQwenForCausalLM.generate` path runs through DeepSpeed Zero-0 in BF16 with
SDPA. The vision tower executes for every request; cached feature bypass is off.

The recorded sample is `scene-0103`, token `f4f86af4da3b49e79497deda5c5f223a`.
Six-camera images have shape `1×6×3×928×1600`; the native prompt has 468 input
tokens and contains actual vehicle state, history and the keep-forward command.
Three requests produced six finite coordinate pairs each (`1×6×2`). The adapter
rejects short text before the native parser can pad missing trajectory points.
Generation is greedy, with seed 42, one beam and a 512-token limit.

Future planning/occupancy targets are removed. Native absent planning slots are
`[None]`; current map labels/masks remain for the publisher's auxiliary IoU
calculation. Tracking state resets and input metadata is copied per request.
This preserves the measured native path without supplying future answers.

The reviewed stack uses complete local Python 3.10.19, PyTorch 2.5.1+rocm6.2,
publisher Transformers commit `1c39974a4c4036fd641bc1191cc32799f85715a4`, and
DeepSpeed 0.14.4 as an explicit compatibility override. The CARAFE HIP patch,
headless OpenCV and process-local library paths require no global changes.
The pinned publisher README lists the complete DriveVLA training launcher as
TODO. The reconstructed fine-tuning recipe below uses its released supervised
model and data components.

## Setup and execution

Follow the [native nuScenes recipe](../native/README.md) for pinned source and
checkpoint acquisition, isolated package installation, operator builds, data
preparation and the bounded serving command. The recipe includes both
models' independent paths and their required compatibility settings.

These checks cover one visible Instinct and three requests. They do not measure
steady-state throughput, task quality or closed-loop driving. See the
[benchmarking protocol](../../../docs/benchmarking.md) before extending the workload.

## Licensing

Source, weights and nuScenes data retain their separate terms. This repository
contains acquisition and execution recipes, not their payloads. Original
notices are retained in [the native recipe](../native/licenses).

## Reconstructed supervised fine-tuning

The publisher release includes the multimodal model's supervised forward pass,
nuScenes conversation builder and label preprocessing. Its complete DriveVLA
training launcher is still marked TODO. This project connects those released
components with an explicit, bounded PyTorch training loop. The optimizer and
training scope below are our reconstruction; checkpoint weights do not recover
the original optimizer state, schedule or full training curriculum.

The input uses the same recorded `scene-0103` observation described above. The
native dataset runs with `llava_train_mode=True` and the UniAD evaluation image
pipeline. Its native training text collator supplies 540 tokens, including 98
supervised tokens and the recorded six-point future trajectory. The native
inference collator batches the frozen perception input. Future planning and
occupancy tensors are excluded from perception; the trajectory answer appears
only in teacher-forcing text labels. Native training and inference prompt
preparation differ, so their token prefixes are recorded separately.

| Setting | Value |
|---|---|
| Trainable modules | Full language model and scene, track and map projectors |
| Frozen modules | Learned UniAD vision tower; unused generic `image_newline` parameter |
| Precision | FP32 trainable weights and AdamW states; BF16 autocast and frozen vision |
| Optimizer | PyTorch AdamW, learning rate `1e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0` |
| Schedule | Constant learning rate; gradient norm clipped to `1.0` |
| Batch and duration | One recorded sample, repeated for three optimizer updates; accumulation `1` |
| Model execution | SDPA; cache off for training; frozen vision executes every update |
| Seed | `42` |
| Post-reload generation | Greedy, one beam, at most 512 new tokens; future targets excluded |

The released `image_newline` tensor contains nonfinite values at load time. It
belongs to the generic image-unpadding branch, which this UniAD-feature path
does not execute. The recipe freezes and preserves its bytes. It checks every
active trainable tensor and gradient for finite values and verifies complete
checkpoint hashes after reload, including that dormant tensor. This restriction
applies to the tested UniAD path; it does not validate generic image unpadding.

Complete the [native environment and recorded input setup](../native/README.md)
first. Then prepare supervised input on a CPU worker and submit one GPU job:

```bash
bash "$WORK_ROOT/project/recipes/driving/opendrivevla/finetuning/prepare_opendrive_training_input.sh" "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT"

bash "$WORK_ROOT/project/recipes/driving/opendrivevla/finetuning/run_opendrive_finetune_job.sh" "$WORK_ROOT" "$MODELS_ROOT" "$DATA_ROOT"
```

The Instinct check updated 302 parameter tensors at each step. Native CE losses
were `0.427243`, `0.391034` and `0.345793`. A deliberate parameter change before
strict reload verified restoration of all 2,046 saved state tensors by exact byte
hashes. Subsequent greedy generation returned six finite coordinate pairs.

The scripts use the reviewed OpenDrive environment without installing additional
packages. Prepared tensors stay in DATA_ROOT, saved weights in MODELS_ROOT and
raw results in WORK_ROOT. The saved checkpoint contains full model weights,
configuration and tokenizer files. Optimizer-state resume is outside this smoke.

This is a repeated-sample execution check using a validation record. It does not
measure generalization, convergence, perception training, the publisher's full
multi-stage objective or held-out driving quality.
