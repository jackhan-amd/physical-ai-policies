# Model selection

The candidate registry is [configs/models.json](../configs/models.json).
Run `python3 -m policy_lab list` for model IDs and
`python3 -m policy_lab plan MODEL_ID` for the locked source and remaining
prerequisites. Workflow states distinguish reviewed smokes, untested candidates
and input access blockers. See [smoke recipes](smoke-recipes.md) for initial
Instinct coverage and [project scope](project-scope.md) for the two execution tracks.

## Robot models

### VLA policies

| Family | Role | Recipe |
|---|---|---|
| OpenVLA | Language-conditioned manipulation | [OpenVLA](../recipes/robotics/openvla/README.md) |
| SmolVLA | Compact robot VLA through LeRobot | [LeRobot](../recipes/robotics/smolvla/README.md) |
| Isaac GR00T N1.7 | Policy with embodiment-specific inputs and actions | [GR00T](../recipes/robotics/groot/README.md) |

### Flow-matching VLAs

| Family | Role | Recipe |
|---|---|---|
| pi0 and pi0.5 | Flow-matching robot action policies | [OpenPI](../recipes/robotics/openpi/README.md) |

### Generalist policy baseline

| Family | Role | Recipe |
|---|---|---|
| Octo | Generalist policy baseline with a JAX implementation | [Octo](../recipes/robotics/octo/README.md) |

### World action models

| Family | Role | Recipe |
|---|---|---|
| FastWAM and DiT4DiT | World action model inference | [Faster action models](../recipes/robotics/faster-action-models/README.md) |

Base checkpoints help exercise model APIs or prepare adaptation. Task success
needs a checkpoint trained for the selected robot, normalization and environment.
Keep the number of predicted actions distinct from the actions actually executed.

## Driving models

### Reasoning VLAs

| Family | Role | Recipe |
|---|---|---|
| Alpamayo 2 Edge | Compact reasoning and trajectory generation | [Edge](../recipes/driving/alpamayo-2-edge/README.md) |
| Alpamayo 1.5 | Reasoning, navigation guidance and trajectory generation | [1.5](../recipes/driving/alpamayo-1.5/README.md) |
| Alpamayo 2 Super | Larger reasoning model with a trained trajectory expert | [Super](../recipes/driving/alpamayo-2-super/README.md) |
| AutoVLA | Trajectory generation with adaptive reasoning | [AutoVLA](../recipes/driving/autovla/README.md) |

### VLA policies

| Family | Role | Recipe |
|---|---|---|
| UniDriveVLA | Driving understanding, perception and planning experts | [UniDriveVLA](../recipes/driving/unidrivevla/README.md) |
| OpenDriveVLA | Driving VLA with 3D perception context | [OpenDriveVLA](../recipes/driving/opendrivevla/README.md) |
| SimLingo | Language-conditioned driving with a CARLA evaluation path | [SimLingo](../recipes/driving/simlingo/README.md) |

### Planner baseline

| Family | Role | Recipe |
|---|---|---|
| DiffusionDrive | Diffusion planner baseline without language reasoning | [DiffusionDrive](../recipes/driving/diffusiondrive/README.md) |

Alpamayo 2 Edge uses PyTorch SDPA by default. Alpamayo 1.5, AutoVLA and the larger
Super model provide other reasoning-policy configurations. Their reviewed
smokes establish execution within the recorded scope; they do not rank speed
or porting effort.

A recorded-data benchmark and a closed-loop driving test measure different
behavior. Select the released checkpoint and native evaluation path before
comparing quality scores. Publisher code may target CUDA and require changes
for ROCm; an available checkpoint does not establish AMD execution support.

## Scope boundary

Vista and Cosmos environment prediction belong in
[physical-ai-worldmodels](https://github.com/jackhan-amd/physical-ai-worldmodels). Models that map observations to robot actions or vehicle trajectories
belong here. Hybrid systems can use both repositories, with a separate result
for each timing boundary. Historical MILE work can be linked after a provenance
review; no MILE measurements have been imported into this catalog.
