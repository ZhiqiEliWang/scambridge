#!/usr/bin/env bash
# Table 1 (RQ1, PsyScam detection): F1, precision and recall of the teacher, the commercial models, the zero-shot and
# Fraud-R1-prompted small models, and ScamBridge on the 729 PsyScam test messages, plus the macro-F1 sentence of
# Section "Detection performance" and appendix Table 14 (false positives by message type, with the Any-PT heuristic FPR
# of the "False Positives" paragraph and the FPR-by-PT-count and call-to-action numbers of the paragraph after the
# table). Prints each table.
#
#   saved  (default) rescore the paper's saved outputs. CPU, ~10 s, <1 GB RAM, no disk.
#   rerun  regenerate the 15 small-model rows (Zero-Shot, Fraud R1, ScamBridge) into $OUT_DIR/runs/table1, then rescore.
#          One GPU with ~8 GB; measured on one RTX PRO 6000 with WORKERS=8: ~6 h with Ollama, ~2.5 h with vLLM
#          (--limit 100: 49 min and 22 min); ~25 GB of checkpoints, ~40 MB of outputs.
#          The teacher row reruns only with WITH_TEACHER=1 (gpt-oss-120b, ~65 GB GPU memory, ~0.5 h), and the
#          Table 14 teacher column and message-type labels need it too (~1.5 h more); the commercial rows only with
#          WITH_API=1 and API keys (see fig3_commercial_pt_prompt.sh). Rows not rerun are rescored from the saved
#          outputs (column "src").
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

step "Table 1 and the macro-F1 sentence" "$PYTHON" -m eval_detector.table1_detection "${RUNS[@]}"
step "Table 14: false positives by message type" "$PYTHON" -m eval_detector.false_positives.table14 "${RUNS[@]}"
