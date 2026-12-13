#!/usr/bin/env bash
# Official AlignScore-large checkpoint; ALIGNSCORE_CKPT selects an existing copy.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
target=${ALIGNSCORE_CKPT:-models/metrics/AlignScore-large.ckpt}
expected=ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d
if [[ ! -f $target ]]; then
  mkdir -p "$(dirname "$target")"
  curl -fL --retry 3 -o "$target.part" \
    https://huggingface.co/yzha/AlignScore/resolve/06cd3881dd3adb495a932c316dbafd69f5561a4e/AlignScore-large.ckpt
  printf '%s  %s\n' "$expected" "$target.part" | sha256sum -c -
  mv "$target.part" "$target"
else
  printf '%s  %s\n' "$expected" "$target" | sha256sum -c -
fi
