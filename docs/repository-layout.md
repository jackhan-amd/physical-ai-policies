# Repository layout

- `recipes/robotics/<project>/` and `recipes/driving/<project>/` own each model project's instructions and runnable adapters.
- `inference/`, `serving/`, `finetuning/` and `setup/` separate workflow roles within a project. Shared upstream projects can cover more than one model.
- `recipes/common/`, `recipes/driving/native/` and `_shared/` hold shared orchestration or acquisition helpers.
- `configs/models.json` registers model recipes and independent validation states. Source locks, environment freezes and accepted summaries stay under `configs/`.
- `policy_lab/`, `tools/` and `tests/` implement catalog, acquisition and repository checks.

The fine-tuning directories contain training loops that start from released
weights. This repository does not implement pretraining from scratch. Inference
runs the model forward path; serving adds a transport and request/response
contract. Keep their verification records distinct even when the public overview
combines them under execution.

Runtime sources, models, data, environments and raw logs stay in configured
storage. Repository-relative paths are public; deployment paths are not.
