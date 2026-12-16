#!/usr/bin/env bash
set -euo pipefail
r="$1"
export PIP_CACHE_DIR="$r/cache/pip" TMPDIR="$r/tmp"
"$r/envs/smolvla/bin/pip" install -c "$r/torch-constraints.txt" eclipse-zenoh==1.10.0 msgpack==1.1.1
"$r/envs/smolvla/bin/pip" freeze > "$r/artifacts/smolvla-serving-freeze.txt"
