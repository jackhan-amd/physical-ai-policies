#!/usr/bin/env bash
# The released CARLA 0.9.15 client used by SimLingo supplies Python 3.10 wheels.
set -euo pipefail
work_root="$1"
export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libatomic.so.1)"):${LD_LIBRARY_PATH:-}"
export PIP_CACHE_DIR="$work_root/cache/pip" TMPDIR="$work_root/tmp"
python3.12 "$work_root/project/tools/prepare_python310.py" --work-root "$work_root"
export LD_LIBRARY_PATH="$work_root/runtimes/python310-20251120/python/lib:$LD_LIBRARY_PATH"
"$work_root/runtimes/python310-20251120/python/bin/python3.10" -m venv "$work_root/envs/simlingo310"
"$work_root/envs/simlingo310/bin/pip" install --upgrade pip==25.3 setuptools==75.6.0 wheel==0.45.1
"$work_root/envs/simlingo310/bin/pip" install --index-url https://download.pytorch.org/whl/rocm6.2 --extra-index-url https://pypi.org/simple \
    torch==2.5.0+rocm6.2 torchvision==0.20.0+rocm6.2 numpy==1.26.4 pillow==11.1.0
"$work_root/envs/simlingo310/bin/pip" install \
    numpy==1.26.4 pandas==2.2.3 pytorch-lightning==2.4.0 torchmetrics==1.6.1 \
    transformers==4.40.1 tokenizers==0.19.1 peft==0.11.1 timm==1.0.11 \
    accelerate==0.30.1 hydra-core==1.3.2 omegaconf==2.3.0 \
    opencv-python-headless==4.11.0.86 pillow==11.1.0 einops==0.8.1 \
    huggingface-hub==0.36.2 sentencepiece==0.2.1 scipy==1.15.3 \
    websockets==15.0.1 msgpack==1.1.1 scikit-learn==1.5.2 scikit-image==0.25.2 \
    carla==0.9.15 imgaug==0.4.0 shapely==2.0.7 matplotlib==3.10.8 \
    ujson diskcache pyquaternion transforms3d jsonlines rich av==15.1.0 line_profiler==4.2.0
"$work_root/envs/simlingo310/bin/pip" uninstall -y opencv-python opencv-python-headless
"$work_root/envs/simlingo310/bin/pip" install --no-deps opencv-python-headless==4.11.0.86
"$work_root/envs/simlingo310/bin/pip" freeze > "$work_root/artifacts/simlingo310-serving-freeze.txt"
PYTHONPATH="$work_root/sources/simlingo" "$work_root/envs/simlingo310/bin/python" -c \
    'import carla; from simlingo_training.dataloader.dataset_driving import Data_Driving; from simlingo_training.models.driving import DrivingModel; print("SIMLINGO_IMPORT_OK")'
