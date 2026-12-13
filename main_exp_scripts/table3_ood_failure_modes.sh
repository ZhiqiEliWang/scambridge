#!/usr/bin/env bash
# Table 3: OOD precision/recall on EPhishLLM. Shares Table 2 predictions.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"

require config/evals/loo_performance_ephishllm_1000.yaml results/evals/loo/performance_ephishllm_1000

RUNS=()
if [[ $MODE == rerun ]]; then
  step "rerun Vanilla FT and ScamBridge on EPhishLLM" run_eval loo_performance_ephishllm_1000.yaml \
    "$OUT_DIR/runs/table2_ephishllm" '^student-after-(vanilla-)?fine-tuning-OOD \('
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Table 3" "$PYTHON" -m eval_detector.table2_ood --table 3 "${RUNS[@]}"
