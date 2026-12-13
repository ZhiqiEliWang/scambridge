#!/usr/bin/env bash
# Tables 1 and 14: PsyScam detection and false-positive analysis.
# Reruns evaluate small models; WITH_TEACHER=1 and WITH_API=1 enable the remaining rows.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"

require config/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml \
  results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458 \
  results/evals/proprietory_models/psyscam_1458 \
  results/evals/false_positives/types.jsonl

RUNS=()
if [[ $MODE == rerun ]]; then
  step "rerun the small models of Table 1" run_eval ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml \
    "$OUT_DIR/runs/table1" '^student-(w-vanilla-prompt|w-fraud-r1-helpful-assistance-prompt|after-fine-tuning-ID) \('
  step "rerun the teacher with the PT prompt (Table 14; only with WITH_TEACHER=1)" run_eval \
    ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml "$OUT_DIR/runs/table1" '^teacher-model'
  if [[ ${WITH_TEACHER:-0} == 1 ]]; then
    serve_model gpt-oss:120b
    step "label the legitimate test messages by type with the teacher (Table 14)" "$PYTHON" -m \
      eval_detector.false_positives.label_types --llm "$LLM" --out "$OUT_DIR/runs/table1/types.jsonl" \
      --workers "$WORKERS" ${LIMIT:+--limit "$LIMIT"}
    stop_model
  fi
  step "rerun the teacher and commercial rows (only with WITH_TEACHER=1 / WITH_API=1)" run_eval \
    proprietary_models_psyscam_1458.yaml "$OUT_DIR/runs/fig3" \
    '^(gpt-oss-120b|gpt-5\.1|gpt-5-mini|gemini-2\.5-pro|claude-haiku-4\.5)-reasoning$'
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Table 1: PsyScam detection" "$PYTHON" -m eval_detector.table1_detection "${RUNS[@]}"
step "Table 14: false positives by message type" "$PYTHON" -m eval_detector.false_positives.table14 "${RUNS[@]}"
