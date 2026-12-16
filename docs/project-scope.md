# Fine-tuning and inference

This project evaluates robot and driving policies from released pretrained
checkpoints. It has two goals: establish model support on AMD GPUs and study
how model architecture and adaptation methods affect behavior and performance.
Pretraining from scratch is outside scope.

| Track | Execution checks | Performance and outcome |
|---|---|---|
| Inference | Checkpoint load, intended GPU backend, input/output contract, finite predictions | Request latency, throughput, memory and native quality metrics |
| Fine-tuning | Supported adaptation method, data pipeline, forward/backward/update, save and reload | Optimizer-step latency, samples/s, memory, loss history and held-out quality change |

Each model has independent validation fields for inference and fine-tuning.
NOT_RUN means the workflow has not been executed here. NOT_REVIEWED means its
upstream availability and prerequisites have not been established yet. Neither
state claims ROCm support. Missing public fine-tuning code should be recorded
as a limitation instead of being treated as a successful inference check.

SMOKE_PASS applies to the named workflow and reviewed hardware, software and
input scope. A synthetic-fixture inference pass does not establish recorded-data
quality or fine-tuning support. Reviewed configurations live in
[reviewed-smokes.json](../configs/reviewed-smokes.json); raw run histories remain local.

Choose a supplied example for each track. Use a task-compatible base checkpoint
and a small, documented data subset for the first fine-tuning run. LoRA, other
adapters and full parameter updates are options only where upstream supports
them. A short optimizer smoke establishes execution; an adaptation study also
needs held-out evaluation before and after fine-tuning.

For trend studies, describe observation encoding, language conditioning,
autoregressive or flow/diffusion action generation, action representation,
reasoning mode and adaptation method. Tie each note to a source revision or
paper. Keep architecture notes separate from local compatibility findings.

The simulator project provides environments for task evaluation. Recorded-data
quality and closed-loop task success supplement inference and fine-tuning;
they do not replace either track's execution and performance checks.
