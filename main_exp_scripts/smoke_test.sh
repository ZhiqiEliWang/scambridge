#!/usr/bin/env bash
# Functional check of the rerun pipeline in a few minutes, without a GPU: downloads one released checkpoint
# (ScamBridge Qwen3-0.6B, 1.2 GB) from Hugging Face, serves it with the chosen backend, classifies a few PsyScam
# test messages, and prints Table 1 with that row rescored from the new outputs (column src = rerun).
# The numbers of that row are meaningless with so few messages; the check is that every step runs.
#
#   bash main_exp_scripts/smoke_test.sh                  Ollama on CPU, 4 messages: ~3 min, 4 GB RAM, 1.5 GB disk
#   bash main_exp_scripts/smoke_test.sh --backend vllm --gpu 0   vLLM needs a GPU (~8 GB)
# Needs: bash setup.sh --ollama (or --vllm).
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args --mode rerun --gpu "" --limit 4 "$@"
export WORKERS=${WORKERS:-2}
require data/eval_datasets/psyscam_hybrid_1458/test.jsonl \
  results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458

RUN="$OUT_DIR/runs/smoke"
rm -rf "$RUN"
step "classify $LIMIT messages with ScamBridge Qwen3-0.6B on $BACKEND" run_eval \
  ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml "$RUN/table1" '^student-after-fine-tuning-ID \(qwen3:0\.6b\)'
n=$(cat "$RUN"/table1/student-after-fine-tuning-ID_qwen3_0.6b.jsonl 2>/dev/null | wc -l)
(( n == LIMIT )) || die "expected $LIMIT outputs in $RUN/table1, found $n"
step "rescore Table 1 with the new outputs" "$PYTHON" -m eval_detector.table1_detection --runs "$RUN"
log "smoke test passed: $n messages classified; the row with src=rerun used them"
