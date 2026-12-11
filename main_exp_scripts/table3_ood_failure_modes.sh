#!/usr/bin/env bash
# Table 3 (RQ1, OOD failure modes): precision and recall of Vanilla FT and ScamBridge on EPhishLLM held out of training
# (500 test messages), and the sentence "precision near 1.0 but recall below 0.2" of Section "Cross-Domain
# Generalization". Prints the table.
#
#   saved  (default) rescore the paper's saved outputs. CPU, ~5 s, <0.5 GB RAM, no disk.
#   rerun  regenerate the 6 small-model outputs into $OUT_DIR/runs/table2_ephishllm (shared with table2_ood_loo.sh, so
#          outputs it already produced are reused), then rescore. One GPU with ~8 GB; ~1.5 h with Ollama at the paper's
#          decode speed; ~15 GB of checkpoints, ~10 MB of outputs.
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
