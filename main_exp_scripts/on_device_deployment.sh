#!/usr/bin/env bash
# Appendix table "On-device deployment": latency per message (detector followed by explainer), peak memory and detector
# F1 of the 0.6B ScamBridge detector and explainer on an iPhone SE (8-bit) and an iPhone 18 Pro (8-bit and 16-bit),
# and of Haiku-4.5 (reasoning, PT-guided prompt) through its API, on the first 100 PsyScam test messages; also the
# iPhone numbers of Section "Practical Integration". Prints the table.
#
#   saved  (default) recompute from the saved iPhone runs (on_device/runs/) and the saved Haiku-4.5 run. CPU, ~1 s.
#   rerun  same as saved: the iPhone runs need the phones, a Mac with Xcode and the app in on_device/ios_app (see
#          on_device/PLAN.md); on_device/summarize_device.py summarizes a new run's CSV.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"

require on_device/runs/iphonese3_lat100 on_device/runs/iphone18pro_lat100 \
  results/evals/proprietory_models/psyscam_1458/claude-haiku-4.5-reasoning-pt.jsonl \
  data/eval_datasets/psyscam_hybrid_1458/test.jsonl
[[ $MODE == rerun ]] && log "rerunning needs the iPhones (see on_device/PLAN.md); recomputing from the saved runs"

step "On-device deployment table" "$PYTHON" -m on_device.table
