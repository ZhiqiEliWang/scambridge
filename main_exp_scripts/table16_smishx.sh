#!/usr/bin/env bash
# Table 16: SmishX accuracy and separate latency measurements.
# Reruns evaluate three students; LATENCY_WORKERS controls timing concurrency (default 1).
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
RUNS=()
if [[ $MODE == rerun ]]; then
  step "rerun SmishX accuracy" run_eval ood_performance_smish_x.yaml "$OUT_DIR/runs/table16_accuracy" '^student-after-fine-tuning \('
  WORKERS=${LATENCY_WORKERS:-1}
  export WORKERS
  step "rerun SmishX latency (WORKERS=$WORKERS)" run_eval latency_smish_x.yaml "$OUT_DIR/runs/table16_latency"
  RUNS=(--runs "$OUT_DIR/runs")
fi
step "Table 16" "$PYTHON" -m eval_detector.table16_smishx --out "$OUT_DIR/table16_smishx" "${RUNS[@]}"
