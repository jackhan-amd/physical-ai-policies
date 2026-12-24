# Robotics

Robot action prediction and manipulation policies. Source and checkpoint pins
come from the shared catalog. SmolVLA, OpenVLA, Octo, GR00T, pi0, pi0.5, FastWAM
and DiT4DiT passed bounded Instinct fine-tuning checks. See [fine-tuning coverage](../../docs/fine-tuning.md) for independent training states.

## VLA policies

- [OpenVLA](openvla/README.md)
- [SmolVLA through LeRobot](smolvla/README.md)
- [Isaac GR00T N1.7](groot/README.md)

## Flow-matching VLAs

- [pi0 and pi0.5 through OpenPI](openpi/README.md)

## Generalist policy baseline

- [Octo](octo/README.md)

## World action models

- [FastWAM and DiT4DiT](faster-action-models/README.md)

Record the embodiment, observation history, action normalization, predicted
action horizon and executed horizon. Evaluate model inference separately from
environment steps and task success. Follow the shared
[benchmarking rules](../../docs/benchmarking.md).
