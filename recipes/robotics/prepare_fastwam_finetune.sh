#!/usr/bin/env bash
# Keep the reviewed serving environment intact; use publisher training dependencies.
set -euo pipefail
r="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp" DS_BUILD_OPS=0 MAX_JOBS=4
python3.12 -m venv "$r/envs/fastwam-training"
base_site=$("$r/envs/torch312-base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
train_site=$("$r/envs/fastwam-training/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$train_site/rocm-base.pth"
"$r/envs/fastwam-training/bin/python" - "$r" <<'PY'
import sys,tomllib
from pathlib import Path
r=Path(sys.argv[1]);config=tomllib.loads((r/'sources/faster-action-models/FastWAM/pyproject.toml').read_text())
skip={'torch','torchvision','torchcodec'}
requirements=[x for x in config['project']['dependencies'] if x.split('==')[0] not in skip]
(r/'artifacts/fastwam-native-training-requirements.txt').write_text(chr(10).join(requirements)+chr(10))
PY
"$r/envs/fastwam-training/bin/pip" install --ignore-installed --no-deps setuptools==75.6.0 wheel==0.45.1
"$r/envs/fastwam-training/bin/pip" install --no-build-isolation -c "$r/torch-constraints.txt" -r "$r/artifacts/fastwam-native-training-requirements.txt" ftfy==6.3.1 opencv-python-headless==4.12.0.88
"$r/envs/fastwam-training/bin/pip" install --no-deps --index-url https://download.pytorch.org/whl/cpu torchcodec==1.0.0+cpu
"$r/envs/fastwam-training/bin/pip" install --no-deps -e "$r/sources/faster-action-models/FastWAM"
"$r/envs/fastwam-training/bin/python" -c 'import distutils.ccompiler; import deepspeed; from fastwam.datasets.lerobot3.robot_video_dataset import RobotVideoDataset; from fastwam.trainer import Wan22Trainer; from fastwam.models.wan22.helpers.loader import _resolve_configs; print("FASTWAM_NATIVE_TRAIN_IMPORT_OK")'
"$r/envs/fastwam-training/bin/pip" freeze > "$r/artifacts/fastwam-training-freeze.txt"
