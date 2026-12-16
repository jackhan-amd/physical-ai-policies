# Benchmarking model policies

## Before execution

Select a publisher example and a checkpoint that matches its task and embodiment.
Pin the source commit, immutable weight revision and input asset revisions.
For a mutable storage URI, retain content hashes of all checkpoint files.
Record package versions and the container digest or environment freeze.
Use isolated environments; do not replace a shared ROCm or PyTorch installation.

Source locks cover the catalog. Tested workflows link their checkpoint pins, executable adapters and software
configurations. Training availability is reviewed separately for each model.
Use the model's workflow status and reviewed configuration to identify tested
hardware and software. A source checkout or successful installation does not
establish model correctness or ROCm support.

## Workload record

Every accepted run needs the model and source revisions; actual GPU name,
architecture, count, backend and runtime versions; precision; input and output
shapes; camera count and image resolution; observation history; prompt or its
hash; random seeds; and all effective model parameters.

For chunked policies, include action dimension, predicted horizon, executed
horizon, denoising steps, normalization statistics and embodiment. For reasoning
VLAs, also include decoding settings, actual reasoning token counts, trajectory
candidate count, guidance, future trajectory horizon and attention backend.
Capture effective defaults from the loaded configuration, including parameters
not explicitly supplied on the command line. Unused paths are outside the claim.

The example JSON is a planning template. No benchmark runner reads it yet.
Resolve its null fields or document why they are inapplicable before a run.

## Serving before fine-tuning

Complete a request/response smoke before starting new fine-tuning work for the
remaining candidates. Use a publisher server when one exists. A serving pass
requires trained checkpoint weights, one asserted HIP GPU, valid finite output
and server cleanup after the bounded run. In-process inference has its own
validation state and does not establish serving support.

Use publisher examples or fixtures. Label synthetic observations explicitly;
they establish execution and shape contracts, without a task-quality claim.
Access restrictions remain blockers. Do not replace gated inputs with invented
observations or mark an untested model as supported.

## Execution and timing

Inspect device use and run one bounded GPU experiment at a time. Assert the
intended HIP device and validate finite outputs and the native shape contract.
Report a CPU fallback as CPU_ONLY; do not aggregate it as AMD GPU throughput.

Separate checkpoint loading and compilation from steady-state timing. Synchronize
the GPU before and after each measured request. Reset inputs outside the clock
when a pipeline mutates them. Retain raw request samples and compile counters.
State whether preprocessing, text encoding, transport, rendering and saving are
inside the clock. Measure the complete requested output, not only its text or
action head, when reporting end-to-end model latency.

Compute requests/s as measured requests divided by their total timed duration.
Report action vectors/s or trajectories/s with the units per request. Record
mean, median, observed range and P95 when the sample count supports it. For the
initial protocol, use at least 30 measured requests for P95; long generations
may use fewer calls with the range and raw samples reported instead.

Begin scaling at batch one, then increase native batches or independent clients
as supported by the upstream API. Keep these experiments distinct. Robot control
rate depends on executed actions and the feedback loop, not the number of vectors
returned in one prediction.

## Quality evaluation

Recorded-data trajectory error and collision proxies are open-loop metrics.
Use the selected benchmark's native definitions and dataset split. Closed-loop
tests require environment version, routes or tasks, controller, execution
horizon, seeds and both simulator and policy commits. Record task success,
completion and infractions separately from inference throughput.

## Fine-tuning

Begin with a released pretrained checkpoint and an upstream-supported adaptation
method. Pretraining from scratch is outside this project. Review the availability
of fine-tuning code, data and checkpoint permissions for each model independently
of its inference path.

Fine-tuning measurements need optimizer, learning rate and schedule,
trainable modules, sequence length, local/global batch, gradient accumulation,
precision, distributed strategy, memory and synchronized optimizer-step timing.
A forward-only inference run does not cover training or optimization.

Record the base checkpoint, adaptation method (such as LoRA or full parameter
updates), adapter rank and target modules where applicable, dataset revisions,
train/validation split, augmentation, loss and checkpoint save/resume behavior.
A bounded smoke must complete forward, backward and optimizer update operations
with finite loss and gradients. This establishes execution, not convergence.

For an adaptation result, retain the loss history and compare the base and
fine-tuned checkpoint on the same held-out evaluation protocol. Report step
latency, samples/s and memory separately from inference performance. Saving an
adapter and reloading it for inference are part of the integration check.

## Evidence and publication

Keep raw samples, final execution logs and generated reports in ignored runtime
storage. Publish reviewed aggregate results only after checking their provenance.
Include the final working command and required workarounds. Shareable artifacts
use repository-relative paths and placeholders for local storage and hosts.
Use only actual model or simulator outputs as result images.
