#!/usr/bin/env bash
# The complete installer uses the shared three-root CLI.
set -euo pipefail
exec bash "$(dirname "$0")/native/prepare_unidrive_runtime.sh" "$@"
