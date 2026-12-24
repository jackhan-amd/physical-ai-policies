# Fine-tuning coverage

Inference, serving and fine-tuning are separate checks. A serving pass does not
establish that an optimizer, training dataset or checkpoint-resume path works.
Start from released pretrained weights; pretraining is outside this project.

## Reviewed GPU checks

| Model | Data | Completed check | Recipe |
|---|---|---|---|
| OpenDriveVLA | Recorded six-camera nuScenes Mini validation observation, native trajectory labels | Three reconstructed SFT updates, 2,046 exact state reloads and observation-only trajectory inference | [OpenDriveVLA](../recipes/driving/opendrivevla/README.md#reconstructed-supervised-fine-tuning) |
| SmolVLA | Recorded PickPlace observation | Three updates, save/reload and inference | [LeRobot](../recipes/robotics/smolvla/README.md) |
| OpenVLA | Complete publisher LIBERO-spatial RLDS suite, 432 episodes | Three native LoRA updates, saved adapter loaded onto a fresh base and finite real-image actions | [OpenVLA](../recipes/robotics/openvla/README.md#bounded-libero-lora-fine-tuning) |
| Octo | Publisher ALOHA RLDS example | Three adaptation updates, finite gradients and matching reload | [Octo](../recipes/robotics/octo/README.md#bounded-fine-tuning-check) |
| SimLingo | Publisher recorded route, 26 driving samples | Three native driving-only updates, full weights reload and waypoint/route inference | [SimLingo](../recipes/driving/simlingo/README.md#bounded-driving-fine-tuning) |
| UniDriveVLA | Recorded nuScenes Mini scene with native vehicle/map/depth targets and mirrored Occ3D labels | Three native full-objective updates, 6,065 exact state/EMA reloads and planning inference | [UniDriveVLA](../recipes/driving/unidrivevla/README.md#bounded-native-fine-tuning) |
| AutoVLA | One recorded OpenScene-mini scene, native No-CoT preprocessing | Three native SFT updates, 825 exact reloaded states and observation-only trajectory inference | [AutoVLA](../recipes/driving/autovla/README.md#bounded-native-no-cot-fine-tuning) |
| Alpamayo 1.5 | One publisher navigation example in PAI chunk 2868 | Three native expert updates, 1,166 exact fresh-reload states and navigation-conditioned trajectory inference | [Alpamayo 1.5](../recipes/driving/alpamayo-1.5/README.md#bounded-native-navigation-fine-tuning) |
| Alpamayo 2 Super | Publisher PAI chunk 0, one-camera debug profile | Three native expert updates, 1,782 exact fresh-reload states and real-history trajectory inference | [Alpamayo 2 Super](../recipes/driving/alpamayo-2-super/README.md#bounded-native-expert-fine-tuning) |
| Alpamayo 2 Edge | Publisher PAI chunk 0, 100 clips, one-camera debug profile | Three native joint CE/flow-matching updates, complete fresh checkpoint reload and real-history trajectory inference | [Alpamayo 2 Edge](../recipes/driving/alpamayo-2-edge/README.md#bounded-native-joint-fine-tuning) |
| DiffusionDrive | One recorded OpenScene-mini scene with official NuPlan map | Three native Lightning updates, strict full reload and current-observation inference | [DiffusionDrive](../recipes/driving/diffusiondrive/README.md#bounded-native-fine-tuning) |
| FastWAM | Complete publisher LIBERO-spatial suite, 434 episodes | Three joint video/action updates; GPU gradients and AdamW; strict weights reload and real-observation inference | [FastWAM](../recipes/robotics/faster-action-models/README.md#bounded-fastwam-fine-tuning) |
| DiT4DiT | Four complete publisher LIBERO suites, 1,693 episodes | Three native joint video/action updates, strict full weights reload and actual-observation inference | [DiT4DiT](../recipes/robotics/faster-action-models/README.md#bounded-dit4dit-fine-tuning) |
| pi0.5 | Publisher LIBERO episode 0 | Three native FP32 updates, strict reload and finite real-observation actions | [OpenPI](../recipes/robotics/openpi/README.md#bounded-pi05-fine-tuning) |
| pi0 | Publisher ALOHA cube-transfer dataset | Three native FP32 updates, strict reload and finite actions from real observations | [OpenPI](../recipes/robotics/openpi/README.md#bounded-pi0-fine-tuning) |
| GR00T N1.7 | Publisher DROID demo, three recorded episodes | Three stock-trainer updates, strict reload and finite actions | [GR00T](../recipes/robotics/groot/README.md#bounded-droid-fine-tuning) |

These are execution checks on one Instinct. They do not establish convergence,
held-out task quality or steady-state training throughput. Accepted parameters
and independent workflow claims are in
[reviewed-smokes.json](../configs/reviewed-smokes.json).

## Publisher training paths

Publisher training paths use the [locked sources](../configs/sources.lock.json).
Code availability is distinct from a completed GPU check.

| Model | Publisher path | Remaining integration requirement |
|---|---|---|
| pi0 | `scripts/train_pytorch.py`, `pi0_aloha_sim` | Reviewed three-step native check; convergence and quality remain unmeasured |
| pi0.5 | Same trainer, `pi05_libero` | Reviewed three-step native episode-subset check; quality remains unmeasured |
| FastWAM | `FastWAM/scripts/train.py` | Reviewed three-step native video/action check; quality remains unmeasured |
| DiT4DiT | `DiT4DiT/DiT4DiT/training/train.py` | Reviewed three-step native DeepSpeed check; quality remains unmeasured |
| OpenVLA | `vla-scripts/finetune.py` | Reviewed three-update native LIBERO LoRA check; quality remains unmeasured |
| DiffusionDrive | NAVSIM `run_training.py` | Reviewed three-update native mini-scene check with real future/map targets; quality remains unmeasured |
| SimLingo | `simlingo_training/train.py` | Reviewed driving-only updates on recorded waypoint/route supervision; VQA/commentary remain unmeasured |
| AutoVLA | `tools/run_sft.py`, SFT and GRPO launchers | Reviewed native No-CoT SFT with genuine future targets and the released action codebook; GRPO remains unmeasured |
| UniDriveVLA | Native Stage 1/2 training launchers | Reviewed native single-GPU updates with full driving labels and training dropout; quality remains unmeasured |
| Alpamayo 1.5 | Separate official `alpamayo-recipes/recipes/alpamayo1_5_sft` | Reviewed one-GPU Stage-2 navigation example; Stage-1 VLM adaptation remains unmeasured |
| Alpamayo 2 Edge | Separate official `alpamayo-recipes/recipes/alpamayo2edge_sft` | Reviewed three-update joint trajectory-only debug profile; navigation/CoT adaptation remains unmeasured |
| Alpamayo 2 Super | Separate official `alpamayo-recipes/recipes/alpamayo2_sft` | Reviewed one-GPU, three-update Stage-2 expert profile; Stage-1 VLM tuning remains unmeasured |
| OpenDriveVLA | Native supervised model/data components; complete launcher remains TODO | Reviewed reconstructed language/projector SFT loop; frozen vision, chosen optimizer settings, no claim to recover the original curriculum |

Training examples must use actual publisher-supported observations and targets.
Inference fixtures and auto-labeling notebooks do not substitute for a reviewed
fine-tuning workload. Any one-GPU, batch or step-count changes must be recorded
with the effective optimizer and data settings.

The separate [official Alpamayo training recipes](https://github.com/NVlabs/alpamayo-recipes/tree/f8528d43ed1433b9a4d09d547facfe371f1ed527/recipes)
were inspected at commit `f8528d43ed1433b9a4d09d547facfe371f1ed527`. They
provide training paths for 1.5, 2 Edge and 2 Super beyond the inference checkouts
listed in the model catalog. Reviewed one-GPU Instinct checks cover the Edge
single-node debug path, Super Stage-2 expert profile and 1.5 Stage-2 navigation
profile.
