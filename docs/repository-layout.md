# Repository layout

| Path | Purpose |
|---|---|
| `recipes/robotics/` | Robot model preparation and publisher example references |
| `recipes/driving/` | Driving VLA and planner preparation references |
| `configs/models.json` | Candidate identities, checkpoint references and validation states |
| `configs/sources.lock.json` | Immutable upstream Git commits |
| `configs/benchmark.example.json` | Workload and timing fields for a future adapter |
| `configs/fine-tuning.example.json` | Adaptation method, data and optimizer fields for a future adapter |
| `policy_lab/` | Catalog CLI and source checkout implementation |
| `tools/` | Repository document and publication checks |
| `tests/` | Catalog and checkout behavior checks without a GPU |
| `.runtime/` | Ignored default storage for runtime payloads and local evidence |

Recipes explain the model-specific work. Configs hold the shared identities and
pins used by tools. Tools perform common operations, so a recipe does not need
its own clone implementation. Model-specific smoke, inference and benchmark
adapters belong together in the relevant recipe directory when implemented.
Keep inference and fine-tuning entry points, dependency specifications and result
records separate within each family. Share compatible environment definitions
only after checking both workflows. Pretraining adapters are outside scope.

Upstream code stays in independent Git checkouts under `sources/` within the
configured storage root. This loose connection preserves upstream history and
licenses. A directory outside this Git checkout can still be on the same worker;
its location does not imply remote computation. Record the actual execution
device in each run.

Changing a source lock does not update an existing checkout automatically.
The fetch tool refuses a different commit, origin or dirty tree. Select a new
storage root when retaining multiple source versions.

The simulator repository owns the environment side of a closed-loop test.
This repository owns observation preparation, policy inference and model
evaluation. Record both repository commits when connecting the two.
