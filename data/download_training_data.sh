#!/usr/bin/env bash
# Download the training data from Hugging Face (dataset ZhiqiEliWang/scambridge-training-data, ~30 MB) into
# data/fine_tuning_data/: the teacher's reasoning traces and PT annotations of the training messages, used for
# fine-tuning (train_detector/, distillation_ablation.sh --retrain) and by main_exp_scripts/fig2_pt_distribution.sh. ~10 s.
#   bash data/download_training_data.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
HF=.venv/bin/hf
[[ -x $HF ]] || { echo "run bash setup.sh first" >&2; exit 1; }
"$HF" download ZhiqiEliWang/scambridge-training-data --repo-type dataset --include "*/*" \
  --local-dir data/fine_tuning_data --quiet > /dev/null
(cd data/fine_tuning_data && find . -name '*.json' | wc -l | xargs echo "data/fine_tuning_data: JSON files:")
sha256sum --quiet -c train_detector/training_data.sha256 && echo "training data checksums OK"
