#!/usr/bin/env bash
# Table 15: device latency, memory and F1 from saved measurements.
# Fresh measurements require the phones and Xcode; see on_device/README.md.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"

require on_device/runs/iphonese3_lat100 on_device/runs/iphone18pro_lat100 \
  results/evals/proprietory_models/psyscam_1458/claude-haiku-4.5-reasoning-pt.jsonl \
  data/eval_datasets/psyscam_hybrid_1458/test.jsonl
[[ $MODE == rerun ]] && log "rerunning needs the iPhones (see on_device/README.md); recomputing from the saved runs"

step "On-device deployment table" "$PYTHON" -m on_device.table
