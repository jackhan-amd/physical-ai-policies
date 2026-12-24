# Autonomous driving

Driving reasoning, trajectory planning and control policies. Source and
checkpoint pins come from the shared catalog. Alpamayo 2 Edge has a reviewed
Instinct inference smoke with its publisher's synthetic fixture. The real-data
navigation example also passed a recorded-input serving check.

## Reasoning VLAs

- [Alpamayo 2 Edge](alpamayo-2-edge/README.md)
- [Alpamayo 1.5](alpamayo-1.5/README.md)
- [Alpamayo 2 Super](alpamayo-2-super/README.md)
- [AutoVLA](autovla/README.md)

## VLA policies

- [UniDriveVLA](unidrivevla/README.md)
- [OpenDriveVLA](opendrivevla/README.md)
- [SimLingo](simlingo/README.md)

## Planner baseline

- [DiffusionDrive](diffusiondrive/README.md)

Record the camera and temporal input profile, ego history, navigation command,
reasoning output length, trajectory candidate count and prediction horizon.
Evaluate model throughput, recorded-data quality and closed-loop driving
separately. Follow the shared [benchmarking rules](../../docs/benchmarking.md).
