#!/usr/bin/env bash
# Fetch public training files or verify the locally patched inputs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() { echo "ERROR: $*" >&2; exit 1; }
[[ $# -le 1 ]] || fail "Choose either --no-romance or --with-romance."
manifest=train_detector/training_data.sha256
case ${1:---no-romance} in
  --with-romance)
    if ! grep -q '/norules_romance.jsonl$' "$manifest" || ! grep -q '/romance_scams_1000/test.jsonl$' reproduction_inputs.sha256; then
      fail "Apply the gated Romance patch first (see README), or use --no-romance."
    fi
    sha256sum --quiet -c reproduction_inputs.sha256 || fail "Missing or modified evaluation inputs. Check the Romance patch."
    echo "Full evaluation input checksums OK." ;;
  --no-romance|--without-romance) ;;
  -h|--help) echo "Usage: bash data/download_training_data.sh [--no-romance | --with-romance]"; exit 0 ;;
  *) fail "Unknown option $1. Choose --no-romance or --with-romance." ;;
esac

data_dir=data/fine_tuning_data
revision=fc7ab757cee7bbff983b264875b2824e69a038e1
missing=()
while read -r _ path; do
  [[ -f $path ]] && continue
  if grep -q '/norules_romance.jsonl$' "$manifest"; then
    fail "Missing patched input $path. Restore the patched copy from the original archives."
  fi
  missing+=("${path#"$data_dir"/}")
done < "$manifest"

if (( ${#missing[@]} )); then
  [[ -x .venv/bin/hf ]] || fail "Run bash setup.sh before downloading training data."
  echo "Downloading ${#missing[@]} public training file(s) from Hugging Face..."
  .venv/bin/hf download ZhiqiEliWang/scambridge-training-data "${missing[@]}" \
    --repo-type dataset --revision "$revision" --local-dir "$data_dir" --quiet > /dev/null
fi
sha256sum --quiet -c "$manifest" || fail "Move the listed files aside and rerun bash data/download_training_data.sh."
echo "Training data checksums OK ($(wc -l < "$manifest") files)."
