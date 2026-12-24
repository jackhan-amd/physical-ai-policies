# Agent guide

This repository maintains recipes and evaluation tools for robot policies and
autonomous driving models. Physics engines and environment generation belong
in the sibling physical-ai-simulators project.

Execution scope is inference and fine-tuning from released checkpoints.
Pretraining from scratch is out of scope. Review upstream fine-tuning availability
separately from inference support; never infer one from the other. Serving has
its own validation state and requires real request/response checks; in-process
inference alone does not establish serving support.

Read README.md, docs/benchmarking.md, configs/models.json and the relevant
recipe before changing an integration. Keep model references, source locks,
recipes and license links consistent.

Use upstream examples before creating new workloads. Keep source code in
pinned external Git checkouts. Keep weights, datasets, environments, credentials,
run histories and generated reports in ignored runtime storage. A storage path
does not imply that computation runs on another server.

Catalog membership and source checkout do not establish GPU compatibility.
Only record GPU validation after checking the actual backend, device, effective
parameters, numerical outputs and timing boundary. Record CPU fallback explicitly.
Do not transplant measurements from another harness without reviewing provenance.
Record static accepted configurations in configs/reviewed-smokes.json and link
them from each validated workflow. Review the adapter hash again after changes.
Keep raw runs and logs local. Distinguish synthetic contract inputs from real
robot or driving observations in every result claim.

Inspect device use before running a bounded GPU job. Run one GPU experiment at
a time unless the user specifies a different allocation. Keep model inference,
fine-tuning, dataset evaluation and closed-loop evaluation distinct. Do not change
shared services, global drivers or unrelated jobs.

Write documentation in English. Preserve upstream notices verbatim. Our MIT
license covers our own files; source, weight and dataset terms remain separate.

Checks from the repository root, with Python 3.12:

```bash
python3 -m unittest discover -s tests -v
python3 -m policy_lab check
python3 tools/check_repository.py
git diff --check
```
