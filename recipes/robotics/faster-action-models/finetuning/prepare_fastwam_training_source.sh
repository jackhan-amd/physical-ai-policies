#!/usr/bin/env bash
set -euo pipefail
r="$1";commit=a5fa73101988870e51f04fe1e7be5da56dda3841
source="$r/compat-sources/fastwam-training"
if [[ ! -e "$source" ]]; then
 mkdir -p "$r/compat-sources"
 GIT_LFS_SKIP_SMUDGE=1 git -C "$r/sources/faster-action-models" worktree add --detach "$source" "$commit"
fi
[[ "$(git -C "$source" rev-parse HEAD)" == "$commit" ]]
patch="$r/project/recipes/robotics/faster-action-models/patches/fastwam-single-gpu-logging.patch"
if git -C "$source" apply --check "$patch"; then
 git -C "$source" apply "$patch"
else
 git -C "$source" apply --reverse --check "$patch"
fi
