# Local execution settings

Activate the isolated Python and ROCm environment required by the selected
recipe before running its commands. Keep deployment wrappers, hostnames,
scheduler configuration and actual storage paths in ignored local files.

Public examples use environment variables for storage and GPU selection:

```bash
export WORK_ROOT="${WORK_ROOT:?Set a disposable work directory}"
export MODELS_ROOT="${MODELS_ROOT:?Set persistent model storage}"
export DATA_ROOT="${DATA_ROOT:?Set persistent data storage}"
export GPU_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}"
export RUN_ID="${RUN_ID:-local-smoke}"
```

Use an ignored `private/` directory or a local environment file for deployment
settings. Exact worker identification and raw run records stay in runtime
storage. Smoke descriptions identify the GPU family as AMD Instinct.
