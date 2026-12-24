# Isaac GR00T N1.7

## Project workflows

[Inference](inference/README.md) · [Serving](serving/README.md) · [Fine-tuning](finetuning/README.md) · [Setup](setup/README.md)


Status: Instinct inference, native ZMQ serving and bounded DROID fine-tuning
smokes passed. Serving uses the publisher synthetic observation; training uses
the provided recorded DROID episodes.

[Publisher repository](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f)

## Source checkout

```bash
python3 -m policy_lab fetch groot-n1.7
python3 -m policy_lab fetch groot-n1.7 --execute
```

The command fetches source code. Follow the installation instructions at the pinned
revision when creating the isolated environment. Acquire Git LFS assets and
submodules separately and record their revisions.

## Checkpoints and publisher examples

### Isaac GR00T N1.7

Checkpoint reference: [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B).

Inputs: Images, embodiment-specific state and language. Outputs: Robot action chunk.

Initial evaluation reference: Provided DROID episodes; task-specific simulation benchmarks.

## Workflow status

| Track | Status |
|---|---|
| Inference | SMOKE_PASS |
| Native ZMQ serving | SMOKE_PASS |
| Fine-tuning from released weights | SMOKE_PASS |

Inference and fine-tuning have separate reviewed configurations. The workload
descriptions below state the data and adaptation method used for each. See the
[project scope](../../../docs/project-scope.md) for acceptance criteria.

## Integration work

Start with the provided DROID sample and PyTorch inference path. Record the embodiment tag, modality keys, execution horizon and full predicted horizon. The base checkpoint also loads a gated Cosmos-Reason2 backbone. TensorRT is a separate backend.

The [bounded native service check](serving/groot_serve.py) loads the trained GR00T weights and Cosmos backbone with strict loading checks. It runs three requests using the publisher observation fixture, verifies finite action chunks, and stops the service. The publisher uses SDPA when FlashAttention is unavailable. See [the serving recipe](../../../docs/serving-smokes.md#gr00t-n17) and [package lock](../../../configs/environments/groot-instinct.txt).

Record effective parameters and timing boundaries under the
[benchmarking rules](../../../docs/benchmarking.md). Report inference, fine-tuning
and closed-loop evaluation separately; pretraining is outside scope.

## Bounded DROID fine-tuning

The [training wrapper](finetuning/groot_finetune_smoke.py) invokes the publisher's
`gr00t/experiment/launch_finetune.py` with the stock dataset and trainer.
The source-pinned `demo_data/droid_sample` contains three recorded episodes
and 727 steps. File hashes, effective TrainingArguments and source/checkpoint
revisions are in the `groot-n17-instinct-droid-ft3` reviewed configuration.

The smoke performs three optimizer steps on one Instinct, batch one, gradient
accumulation one, AdamW at learning rate `1e-4`, cosine scheduling, warmup ratio
`0.05`, weight decay `1e-5` and gradient norm limit `1.0`. The projector, diffusion
model and vision-language normalization are trainable; the visual and language
backbone remain frozen. There are 1,620,515,968 trainable parameters. Model
parameters are FP32 during training with native BF16 autocast; reload uses BF16.
The embodiment is `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` with action horizon 40.

Finite native loss and all populated GPU gradients were checked at every step.
The first warmup update has zero learning rate; subsequent updates changed the
checked parameter. The final checkpoint loads strictly, and that parameter
matches at reload precision. Post-reload inference on the publisher synthetic
contract fixture returns finite `eef_9d` (`1×40×9`), `gripper_position` (`1×40×1`)
and `joint_position` (`1×40×7`) action chunks. The synthetic fixture is used only
for the reload contract check, not as training data.

Prepare the serving environment, pinned GR00T/Cosmos checkpoints and source
first, using [the serving instructions](../../../docs/serving-smokes.md#gr00t-n17).
Then refresh `$WORK_ROOT/project` from this checkout and run:

```bash
bash recipes/robotics/groot/finetuning/prepare_groot_finetune.sh "$WORK_ROOT" "$DATA_ROOT"
# Inspect current GPU allocations; wait for any other smoke to finish.
bash recipes/robotics/groot/finetuning/run_groot_finetune_job.sh "$WORK_ROOT" "$MODEL_ROOT" "$DATA_ROOT"
```

The preparation script verifies Git LFS content hashes and keeps data in
`DATA_ROOT`. TorchCodec 1.0.0's CPU wheel uses the existing PyAV 15.1.0 bundled
FFmpeg libraries for video decoding; model forward, backward and optimizer
operations use the ROCm GPU. Links are process-local and do not install system
libraries. PyArrow 18.1.0 preserves the environment's NumPy 1.26.4 compatibility.
W&B is installed for native imports but external tracking is disabled.

ROCm overrides `training.tf32=False` to avoid Transformers' CUDA-specific
capability gate; BF16 training remains enabled. The stock loader uses two
workers, shard size 16 and eight shards per epoch. Multiprocessing temporary
files use a guarded node-local scratch directory; model/data storage remains
in the configured persistent roots. The launcher retains the reviewed MIOpen
cache settings.

This is a forward/backward/update, save and inference-reload check. It does not
establish convergence, held-out task quality, optimizer-state resume or training
throughput. The saved checkpoint contains model weights; `save_only_model` is
explicitly enabled.

## Licensing

Upstream source retains its license and notices. Check the model card, backbone
terms and dataset conditions before use or redistribution. Their payloads are
acquired separately from this repository.
