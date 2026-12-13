#!/usr/bin/env bash
# Figure 5: PT identification micro-F1 on PsyScam scams.
# Reruns share Table 1/2 outputs; WITH_TEACHER=1 also reruns the teacher.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"

require config/evals/pt_correctness.yaml data/hybrid_data/clean_psyscam_hybrid.jsonl \
  results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458 results/evals/loo/performance_psyscam_1458

RUNS=()
if [[ $MODE == rerun ]]; then
  step "rerun the teacher (only with WITH_TEACHER=1) and the zero-shot models" run_eval \
    ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml "$OUT_DIR/runs/table1" \
    '^(teacher-model|student-b4-fine-tuning \((qwen3:0\.6b|qwen3:1\.7b|deepseek-r1:1\.5b)\))'
  step "rerun ScamBridge ID and OOD on PsyScam" run_eval loo_performance_psyscam_1458.yaml \
    "$OUT_DIR/runs/table2_psyscam" '^student-after-fine-tuning-(ID|OOD) \('
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Figure 5" "$PYTHON" -m eval_detector.fig5_pt_reasoning --out "$OUT_DIR/fig5_pt_reasoning" "${RUNS[@]}"
