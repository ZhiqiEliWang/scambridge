#!/usr/bin/env bash
# Figure 5 (RQ1, PT reasoning ability): micro-F1 of the PTs that the teacher, the zero-shot small models (PT prompt) and
# ScamBridge (ID: trained on all three datasets; OOD: trained without PsyScam) identify in the 376 PsyScam test scams,
# against the PsyScam PT labels. Prints the plotted values with the paper's bar labels and writes
# $OUT_DIR/fig5_pt_reasoning/pt_correctness_micro_f1_grouped.pdf.
#
#   saved  (default) rescore the paper's saved outputs. CPU, ~15 s, <1 GB RAM.
#   rerun  regenerate the 9 small-model outputs, then rescore: the zero-shot runs go into $OUT_DIR/runs/table1 and the
#          ScamBridge ID/OOD runs into $OUT_DIR/runs/table2_psyscam, so outputs already produced by
#          table1_detection.sh or the Table 2 script are reused. One GPU with ~8 GB; ~7 h with Ollama, sequential
#          (~2.8 h zero-shot, ~4.1 h ScamBridge); ~15 GB of checkpoints. The teacher bar reruns only with
#          WITH_TEACHER=1 (gpt-oss-120b, ~65 GB GPU memory, ~1.5 h); otherwise it is rescored from the saved output.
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
