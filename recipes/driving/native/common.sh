#!/usr/bin/env bash
set -euo pipefail
recipe_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_ROOT= MODELS_ROOT= DATA_ROOT=
while (($#)); do
 case "$1" in
  --work-root) WORK_ROOT="$2"; shift 2;;
  --models-root) MODELS_ROOT="$2"; shift 2;;
  --data-root) DATA_ROOT="$2"; shift 2;;
  *) echo "Unknown argument: $1" >&2; exit 2;;
 esac
done
: "${WORK_ROOT:?--work-root required}" "${MODELS_ROOT:?--models-root required}" "${DATA_ROOT:?--data-root required}"
mkdir -p "$WORK_ROOT"/{artifacts,cache/pip,tmp,runtimes,wheels}
export PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip" TMPDIR="$WORK_ROOT/tmp" MPLBACKEND=Agg
cli=(--work-root "$WORK_ROOT" --models-root "$MODELS_ROOT" --data-root "$DATA_ROOT")
