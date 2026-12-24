# Closed-loop integration

Reviewed feedback checks are maintained in
[physical-ai-evaluation](https://github.com/jackhan-amd/physical-ai-evaluation):

| Connection | Accepted scope |
|---|---|
| OpenVLA + LIBERO | Three GPU action generations, distinct fresh policy images and changed simulator state |
| pi0.5 + LIBERO | Three GPU replans and fifteen environment steps with fresh camera/state feedback |
| MILE native actor + RSSM | Six GPU latent transitions, exact state feedback and a controlled action-conditioning check |

See the [accepted results](https://github.com/jackhan-amd/physical-ai-evaluation/blob/main/docs/results.md)
and [pinned commands](https://github.com/jackhan-amd/physical-ai-evaluation/blob/main/docs/recipes.md).
The two LIBERO checks use CPU physics/rendering and GPU policy inference.
They do not measure task-success rates or feedback-loop throughput. The MILE
check uses learned imagination with a diagnostic fixture, without physical
driving. The protocol below describes the further quality and driving evaluations.

## Further evaluation: policy to simulator

Start with OpenVLA and LIBERO using the publisher's
[native evaluation loop](https://github.com/openvla/openvla/blob/c8f03f48af692657d3060c19588038c7220e9af9/experiments/robot/libero/run_libero_eval.py).
Select a released LIBERO-compatible checkpoint and its own normalization key;
the base serving checkpoint and three-update smoke are not task-success baselines.
Retain the supplied tasks and initial states. The native adapter defines camera
preprocessing and gripper normalization/sign handling before `env.step`.

Begin with one provided task and initial state for an execution smoke. Then run
the matching suite under the publisher evaluation protocol. Pin the simulator,
controller, policy checkpoint, task assets, initial states and seed before that
comparison. Headless rendering must return actual new observations after action
execution. Record physics and rendering devices independently from policy GPU
execution; a CPU physics environment is not an AMD GPU simulator benchmark.

Measure policy-only latency, environment-step/render latency and complete
observation-to-next-observation latency separately. Report native task success,
episode length, termination reason, action clipping and invalid outputs. Retain
actual rollout videos. Do not infer a useful control rate from action-vector
throughput alone.

## Further evaluation: driving policy to world model

Vista's [pinned sampling documentation](https://github.com/OpenDriveLab/Vista/blob/cc9821b4253ca7987c32757613d2fc2448fa9f5d/docs/SAMPLING.md)
includes trajectory, command, steering and goal conditioning. The local IMG
benchmark exercised action-free generation. An action-conditioned integration
therefore needs a separate checkpoint-key and conditioning-path check.

First replay a supplied driving observation with its native action condition.
Then compare two different supplied action conditions with the same observation
and random seed. Check that the actual conditioning tensors differ, reach the
model and affect the predicted future. Record coordinate frames, units, horizon,
camera calibration and timestamp alignment before connecting a driving planner.
No planner/world-model pairing is validated by this plan.

Start with offline, bounded rollouts; the published video-generation latencies
do not establish real-time control. Pass the planner's compatible action or trajectory to
the world model, take only the agreed next observation interval and feed it back
to the policy. Keep generated-state consistency and drift checks separate from
physical task success. Generated video alone cannot supply collision ground
truth or establish a physically valid transition.

Cosmos's current seven-camera video2world test has no reviewed external action
interface. Confirm a suitable native control path before treating it as an
interactive action-conditioned environment. FastWAM and DiT4DiT remain in the
policy repository for action prediction and fine-tuning; their names alone do
not establish an interchangeable dynamics interface.

## Ownership

The evaluation repository connects pinned components and owns the feedback
runner. The policy repository owns model inference and observation/action adaptation.
The world-model repository owns conditional future generation and its state
contract. The simulator repository owns engine configuration and environment
execution. A connected result records all participating source revisions,
independent component devices and the complete timing boundary.
