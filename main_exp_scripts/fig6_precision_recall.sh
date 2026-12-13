#!/usr/bin/env bash
# Figure 6: Table 1 students and the PT-guided teacher.
# Reruns share Table 1 inference and options.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"
RUNS=()
if [[ $MODE == rerun ]]; then
  step "regenerate Table 1 predictions" bash "$ROOT/main_exp_scripts/table1_detection.sh" "$@"
  RUNS=(--runs "$OUT_DIR/runs")
fi
step "Figure 6 and the plotted values" "$PYTHON" -m eval_detector.fig6_precision_recall \
  --out "$OUT_DIR/fig6_precision_recall" "${RUNS[@]}"
