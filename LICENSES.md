# External project licenses

Our catalog, documentation and source-acquisition tools use the MIT license in LICENSE. Upstream model code, weights and data are separate downloads and retain their own terms. Upstream model implementations remain in separately acquired checkouts.

The following table links every registered source at its locked revision. Review the license files in that checkout and each linked model card before use or redistribution. A source license does not cover every backbone, checkpoint or dataset.

| Source | Locked source and license files |
|---|---|
| openvla | [Upstream tree](https://github.com/openvla/openvla/tree/c8f03f48af692657d3060c19588038c7220e9af9) |
| openpi | [Upstream tree](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) |
| lerobot | [Upstream tree](https://github.com/huggingface/lerobot/tree/aa0428e97b1cb2e31e4a5215d93f6972fab59cee) |
| groot | [Upstream tree](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f) |
| octo | [Upstream tree](https://github.com/octo-models/octo/tree/241fb3514b7c40957a86d869fecb7c7fc353f540) |
| faster-action-models | [Upstream tree](https://github.com/AMD-AGI/faster-action-models/tree/a5fa73101988870e51f04fe1e7be5da56dda3841) |
| alpamayo2-edge | [Upstream tree](https://github.com/NVlabs/alpamayo2-edge/tree/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e) |
| alpamayo1.5 | [Upstream tree](https://github.com/NVlabs/alpamayo1.5/tree/36aeb4c5938cbc2eb2aed33b22434773da4ab639) |
| alpamayo2 | [Upstream tree](https://github.com/NVlabs/alpamayo2/tree/59776920bbd981f2c989213bba5ee8594e71ed1d) |
| autovla | [Upstream tree](https://github.com/ucla-mobility/AutoVLA/tree/ba34eed74ce6729e7986592d0e66cbaca397b4fa) |
| unidrivevla | [Upstream tree](https://github.com/xiaomi-research/unidrivevla/tree/9ab5308c8146cd1124d11cbc315144852b56b5bb) |
| opendrivevla | [Upstream tree](https://github.com/DriveVLA/OpenDriveVLA/tree/10e8095bc618d508cb70cca37b6956ac4db6e9f3) |
| simlingo | [Upstream tree](https://github.com/RenzKa/simlingo/tree/743b243afd6cf5ff51b9fa1f8cac86f22d569684) |
| diffusiondrive | [Upstream tree](https://github.com/hustvl/DiffusionDrive/tree/9b52ed0ec06b073d82d6f392ab084c7b301c8681) |

Alpamayo model cards identify OpenMDW-1.1 for the listed weights and Apache-2.0 for the reference code. GR00T weights have separate NVIDIA model terms. OpenPI also includes backbone-specific terms. Consult the pinned releases for the complete conditions; these notes do not replace their license text.

Model card and checkpoint links are in [the catalog](docs/model-catalog.md). If an integration later copies or modifies upstream code, preserve its notices verbatim and document the affected files here.

## Supporting code and the MMCV compatibility patch

The NAVSIM recipes acquire [nuplan-devkit at the reviewed commit](https://github.com/motional/nuplan-devkit/tree/ce3c323af01c0d7ec5672f7832ef53f9c679aab0).
OpenPI uses its own [pinned LeRobot dependency](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5).
Octo uses [dlimp at its pinned revision](https://github.com/kvablack/dlimp/tree/5edaa4691567873d495633f2708982b42edf1972).
These sources retain their notices in the external checkouts.

The [CARAFE HIP patch](recipes/driving/unidrivevla/patches/mmcv-carafe-hip-half.patch) applies
an explicit half-precision shuffle cast to the MMCV code shipped with the pinned
UniDriveVLA source. Its original notice, `Copyright (c) OpenMMLab. All rights reserved`,
is preserved. The upstream [MMCV license](licenses/mmcv-LICENSE.txt) is included
verbatim. A successful operator build alone does not establish UniDriveVLA model
support; its catalog state records GPU inference separately.

The [Python runtime acquisition tool](tools/prepare_python310.py) downloads a
pinned [python-build-standalone release](https://github.com/astral-sh/python-build-standalone/releases/tag/20251120).
The runtime and its bundled licenses remain in disposable storage. This
repository distributes the acquisition recipe, not the runtime binaries.

The [aggregation build patch](recipes/driving/unidrivevla/patches/unidrive-aggregation-hip-filenames.patch)
changes a source filename in UniDriveVLA's extension setup so HIPify keeps the
binding and device kernel as separate translation units. The recipe copies the
unmodified binding inside the external checkout; its original contents and
notices are retained. No model or dataset payload is redistributed here.

The Octo adaptation recipe downloads the example RLDS dataset from the
publisher's Berkeley host. Data stay in configured external storage; the
repository license does not grant rights to that dataset.

The [OpenDriveVLA CARAFE patch](recipes/driving/opendrivevla/patches/opendrive-mmcv-carafe-hip-half.patch) applies the same explicit HIP half cast to that project's separately pinned MMCV checkout. The OpenMMLab notice and [MMCV license](licenses/mmcv-LICENSE.txt) also apply.

## Native driving preparation dependencies

[UniDriveVLA's notice](recipes/driving/native/licenses/UniDriveVLA-LICENSE.txt)
and [OpenDriveVLA's notice](recipes/driving/native/licenses/OpenDriveVLA-LICENSE)
are retained verbatim beside their preparation recipes. External source checkouts
also keep their own notices.

The UniDrive runtime acquires FlashAttention 2.7.4.post1 at commit
`5231d95fe13733fb534c01895f7ea88c6a6c7793` and enables its official Triton AMD
backend. Its [license](recipes/driving/native/licenses/FlashAttention-LICENSE)
is retained verbatim. The GEOS helper extracts checksum-verified GEOS 3.11.4
libraries from the official Shapely 2.0.7 wheel into disposable storage; the
[GEOS license](recipes/driving/native/licenses/LICENSE_GEOS) is retained verbatim.
No wheel or shared-library payload is redistributed here.

The nuScenes mini, CAN bus, map expansion, publisher UniAD metadata and GPT-Driver
cache remain separately acquired data. Their content hashes and original
acquisition URLs are in the preparation scripts; the repository MIT license
does not replace their terms.

The [FastWAM single-GPU logging patch](recipes/robotics/faster-action-models/patches/fastwam-single-gpu-logging.patch)
guards optional DeepSpeed log metadata for the publisher's direct Python
launcher. It leaves model and loss calculations in the pinned source. The
[FastWAM MIT license](licenses/fastwam-LICENSE.txt) and the
[repository Apache-2.0 license](licenses/faster-action-models-LICENSE.txt) are
retained verbatim. File-specific headers in the pinned source also apply. The source worktree keeps its original notices; model and
LIBERO dataset payloads remain separate acquisitions.

## Fine-tuning data and supporting packages

OpenVLA's RLDS path acquires the publisher's
[dlimp fork at its reviewed revision](https://github.com/moojink/dlimp_openvla/tree/040105d256bd28866cc6620621a3d5f7b6b91b46).
Its notices remain in the external checkout and installed package. TensorFlow,
TensorFlow Graphics and TensorFlow Addons retain their package licenses.

DiffusionDrive's native target builder uses the official NuPlan map archive
named in the pinned publisher download recipe. The map helper keeps the archive's
`LICENSE` in the external data directory. The map, OpenScene data, pretrained
weights and trajectory anchor payloads are separate acquisitions; this repository
redistributes the acquisition and validation tools only.

The separate [official Alpamayo training recipes](https://github.com/NVlabs/alpamayo-recipes/tree/f8528d43ed1433b9a4d09d547facfe371f1ed527)
are pinned in [the training source lock](configs/training-sources.lock.json).
They retain their Apache-2.0 license and file-specific NVIDIA notices in the
external checkout. Our wrappers import that code; model and PAI dataset terms
remain separate.

The Alpamayo 1.5 training recipe also imports the independently pinned
[NVlabs/alpamayo backend](https://github.com/NVlabs/alpamayo/tree/f3198c2f6158e1158ae8cb4fc7d7716bd25085bb).
Its Apache-2.0 license and NVIDIA file notices remain in that external checkout.
The source lock binds each separately versioned training backend to its model;
inference checkouts keep their existing revisions.

UniDriveVLA fine-tuning uses the separately pinned
[FlashAttention training backend](https://github.com/Dao-AILab/flash-attention/tree/060c9188beec3a8b62b33a3bfa6d5d2d44975fab)
and its Triton dependency. Their license notices remain in the external checkout
and installed packages. The small import patch is recorded by the recipe.
Occ3D labels are acquired from a pinned community mirror; original Occ3D and
nuScenes terms remain applicable. The repository does not redistribute these
labels, sensor payloads or model weights.

## Recorded example images

The Alpamayo project evidence folders contain individual camera frames from
the exact prepared native inference inputs. These are input visualizations, not
model predictions. Their input hashes match the reviewed preparation records.
The publisher dataset and model terms linked in each recipe remain applicable;
our MIT license does not relicense the underlying examples.
