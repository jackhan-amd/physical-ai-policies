# Physical AI policies on AMD GPUs

Recipes for inference and fine-tuning of robot action models and autonomous
driving policies on AMD GPUs. The catalog covers manipulation VLAs, world action
models and driving planners, with architecture notes and model support checks.
Physics simulation and environment generation belong in the sibling
[physical-ai-simulators](https://github.com/jackhan-amd/physical-ai-simulators) project.
Future scene and environment prediction is maintained in
[physical-ai-worldmodels](https://github.com/jackhan-amd/physical-ai-worldmodels).

Each catalog entry pins its upstream source commit. Inference, serving and
fine-tuning have independent validation states. The Instinct results below are
bounded smoke checks; other configurations need their own execution evidence.

## Physical AI on ROCm series

[Project overview and workflow](https://jackhan-amd.github.io/robotics/)

| Repository | Scope |
|---|---|
| [physical-ai-simulators](https://github.com/jackhan-amd/physical-ai-simulators) | GPU physics, rendering and environment scaling |
| [physical-ai-policies](https://github.com/jackhan-amd/physical-ai-policies) | Robot and driving policy inference, serving and fine-tuning |
| [physical-ai-worldmodels](https://github.com/jackhan-amd/physical-ai-worldmodels) | Future-observation and latent-state prediction |
| [physical-ai-evaluation](https://github.com/jackhan-amd/physical-ai-evaluation) | Action-to-environment feedback checks with pinned components |

## Instinct smoke checks

| Model | Inference | Serving | Fine-tuning | Scope |
|---|---|---|---|---|
| SmolVLA | SMOKE_PASS | SMOKE_PASS, native Zenoh | SMOKE_PASS | One recorded PickPlace observation; three optimizer updates; save, reload and inference |
| Alpamayo 2 Edge | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded navigation serving input; three official joint-training updates with one camera and actual egomotion targets |
| GR00T N1.7 | SMOKE_PASS | SMOKE_PASS, native ZMQ | SMOKE_PASS | Publisher serving fixture; three DROID training updates, strict save/reload and inference |
| OpenDriveVLA | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS, reconstructed SFT | Recorded six-camera input; three language/projector updates, full weights reload and six-point trajectory inference |
| UniDriveVLA | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded six-camera input; three native full-label updates, exact weights/EMA reload and planning inference |
| Alpamayo 1.5 | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded four-camera input; three native navigation-conditioned expert updates, exact fresh reload and trajectory inference |
| Alpamayo 2 Super | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded serving input; three native expert updates with one camera, exact full-state fresh reload and trajectory inference |
| pi0 | SMOKE_PASS | SMOKE_PASS, WebSocket | SMOKE_PASS | Publisher serving fixture; three real ALOHA training updates and strict reload |
| pi0.5 | SMOKE_PASS | SMOKE_PASS, WebSocket | SMOKE_PASS | Publisher serving fixture; three real LIBERO training updates and strict reload |
| Octo | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Publisher checkpoint serving fixture; three ALOHA adaptation updates, save and matching reload |
| DiffusionDrive | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded OpenScene serving input; three native training updates with genuine future/map targets |
| AutoVLA | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded OpenScene input; three native No-CoT SFT updates, exact weights reload and observed-history trajectory inference |
| SimLingo | SMOKE_PASS | SMOKE_PASS, WebSocket adapter | SMOKE_PASS | Recorded driving input; three native driving-only updates, strict weights reload and waypoint/route inference |
| OpenVLA | SMOKE_PASS | SMOKE_PASS, HTTP | SMOKE_PASS | Publisher serving fixture; three native LoRA updates on recorded LIBERO-spatial data, fresh-base adapter reload |
| FastWAM | SMOKE_PASS | SMOKE_PASS, WebSocket | SMOKE_PASS | Publisher serving fixture; three native video/action training updates on recorded LIBERO-spatial data |
| DiT4DiT | SMOKE_PASS | SMOKE_PASS, WebSocket | SMOKE_PASS | Publisher serving fixture; three native joint video/action updates on recorded LIBERO data, strict weights reload |

Each serving and fine-tuning case used one visible Instinct. The model recipes
record the tested ROCm environments, native interfaces and compatibility settings.
Throughput, convergence and task quality remain outside these bounded checks.
OpenDriveVLA uses a reconstructed supervised loop around released native model and data
components. Its recipe distinguishes the chosen optimizer settings from the
publisher's unreleased complete training launcher.

See [serving checks](docs/serving-smokes.md) and
[fine-tuning coverage](docs/fine-tuning.md) for tested paths and publisher
training availability. [The smoke recipes](docs/smoke-recipes.md) and
[reviewed configurations](configs/reviewed-smokes.json) contain execution
commands, parameters and acceptance checks.

## Scope

Start from released pretrained checkpoints. The two execution tracks are
inference and fine-tuning; pretraining from scratch is outside this project.
Fine-tuning can use LoRA, adapters or full parameter updates where the selected
upstream model supports them. Record support and measurements for each track
independently.

Use the work to study model architectures and adaptation methods alongside
AMD GPU compatibility and performance. See [project scope](docs/project-scope.md)
for acceptance criteria and the distinction between a smoke and a useful result.

## Robotics

Robot policies take observations and task instructions and return robot actions.
Recipes live under [`recipes/robotics/`](recipes/robotics/README.md).

| Evaluation group | Models |
|---|---|
| VLA policies | OpenVLA, SmolVLA, Isaac GR00T N1.7 |
| Flow-matching VLAs | pi0, pi0.5 |
| Generalist policy baseline | Octo |
| World action models | FastWAM, DiT4DiT |

Measure action prediction latency and throughput first. Evaluate task success
with the matching robot embodiment and manipulation environment.

## Autonomous driving

Driving policies take road observations and vehicle context and return planned
trajectories or control actions. Recipes live under
[`recipes/driving/`](recipes/driving/README.md).

| Evaluation group | Models |
|---|---|
| Reasoning VLAs | Alpamayo 2 Edge, Alpamayo 1.5, Alpamayo 2 Super, AutoVLA |
| VLA policies | UniDriveVLA, OpenDriveVLA, SimLingo |
| Planner baseline | DiffusionDrive |

Measure complete trajectory generation latency and throughput first. Keep
recorded-data trajectory quality and closed-loop driving outcomes separate.

These groups describe the main evaluation role. A VLA can also use flow matching;
the grouping does not imply that those architectures are mutually exclusive.

The [model catalog](docs/model-catalog.md) links each candidate to its checkpoint
reference and recipe. A listed model is a candidate, not an AMD compatibility
claim. Source code, model weights and datasets have separate license terms.

## Start here

The catalog tools use Python 3.12 and Git, with no Python package dependencies.
Run from this checkout:

```bash
python3 -m policy_lab list
python3 -m policy_lab list --domain robotics
python3 -m policy_lab list --domain driving
python3 -m policy_lab list --domain driving --kind reasoning_vla
python3 -m policy_lab check
python3 -m policy_lab plan alpamayo-2-edge
```

On Windows, `uv run --offline --python 3.12 --no-project python -m policy_lab check`
runs the same check when a Python 3.12 interpreter is already cached.

Preview a source checkout, then acquire it at the locked commit:

```bash
python3 -m policy_lab fetch alpamayo-2-edge
python3 -m policy_lab fetch alpamayo-2-edge --execute
```

The default storage root is the ignored `.runtime/` directory. Set
`POLICY_STORAGE_ROOT` or pass `--storage-root /path/to/policy-storage` to use
another location. Fetching checks out source code only. It skips Git LFS
payloads and submodules, downloads no weights and launches no model.

Read the model recipe before preparing its environment. Each recipe identifies
the publisher example, tested software and compatibility settings. The `plan`
command reports prerequisites and reviewed workflow status. SmolVLA and
Alpamayo 2 Edge also have standalone smoke adapters; the recorded-data Alpamayo
adapter requires publisher dataset approval.

## Closed-loop integration

The [feedback integrations](docs/closed-loop.md) are maintained in
[physical-ai-evaluation](https://github.com/jackhan-amd/physical-ai-evaluation).
OpenVLA/LIBERO and pi0.5/LIBERO passed bounded observation/action feedback
checks. MILE passed a separate native actor/RSSM latent feedback check.
Task-success rates and feedback-loop throughput were not measured.

## Evaluation scope

Keep model inference, fine-tuning, recorded-data quality evaluation,
and closed-loop task evaluation separate. Report request latency and throughput
with the complete workload shape and timing boundary. Action vectors per second
do not establish a robot control frequency, and a generated trajectory does not
establish successful driving.

See [benchmarking rules](docs/benchmarking.md), the
[inference parameter template](configs/benchmark.example.json),
[fine-tuning parameter template](configs/fine-tuning.example.json) and
[repository layout](docs/repository-layout.md). Generated reports, raw runs,
weights and datasets remain outside tracked source files.

## Development

```bash
python3 -m unittest discover -s tests -v
python3 -m policy_lab check
python3 tools/check_repository.py
git diff --check
```

These checks cover the catalog and source-acquisition tool. They do not run a
model. Our files use the [MIT license](LICENSE); external projects retain their
own [source, weight and dataset terms](LICENSES.md).
