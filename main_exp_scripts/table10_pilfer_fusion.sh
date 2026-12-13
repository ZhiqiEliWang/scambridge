#!/usr/bin/env bash
# Table 10 (RQ3, ScamBridge and PILFER on email): PR-AUC, F1, precision, recall and recall at 1% FPR of PILFER,
# ScamBridge (raw label and calibrated head), their mean and their fusion on Nazario phishing + SpamAssassin ham, with
# the numbers of "The Layers Compose" and appendix Tables 17 (false positives by stratum), 18 (Phishpedia-based
# checker) and 19 (PILFER inputs outside email). Prints each table.
#
#   saved  (default) recompute from the saved per-email scores. CPU, ~40 s, ~0.3 GB RAM, no disk. The first run
#          downloads Phishpedia's brand -> domain list (~0.2 MB) into data/phishpedia/.
#   rerun  download the corpora (~21 MB, checksummed), rebuild the 6,421-email corpus (byte-identical to the saved
#          one), score it with the released qwen3_1.7b_psyscam_romance_ephishllm checkpoint into
#          $OUT_DIR/runs/table10_pilfer_fusion, then recompute. One GPU with ~20 GB (8 concurrent 16k-token contexts;
#          lower WORKERS for less); ~8.5 h with Ollama (measured: 2,869 emails per GPU in 3.7-4.0 h on an
#          RTX PRO 6000 at 8 concurrent requests); ~3.5 GB checkpoint, ~70 MB data and outputs.
#          The Phishpedia brand reads (gpt-oss-120b) rerun only with WITH_TEACHER=1 (~65 GB GPU memory, ~10 min
#          on vLLM); otherwise Table 18 uses the saved reads with the rerun ScamBridge scores.
#          --limit N scores an evenly spaced subset of N emails; the tables need N >= 20 for the 5-fold split.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"

SAVED=results/evals/email_fusion
[[ -f data/phishpedia/domain_map.json ]] || step "download Phishpedia's brand -> domain list" \
  "$PYTHON" -m eval_detector.fusion.phishpedia_kb
require $SAVED/email_corpus.jsonl $SAVED/email_scores.jsonl $SAVED/phishpedia_brands.jsonl \
  data/phishpedia/domain_map.json \
  results/evals/loo/performance_psyscam_1458/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl \
  results/evals/loo/performance_ephishllm_1000/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl \
  results/evals/loo/performance_romance_scams_1000/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl \
  results/evals/ood/performance_smish_x/student-after-fine-tuning_qwen3_1.7b.jsonl

ARGS=()
if [[ $MODE == rerun ]]; then
  RUN=$OUT_DIR/runs/table10_pilfer_fusion
  MAIL=data/real_world_data/email_corpora
  mkdir -p "$RUN"
  step "download the SpamAssassin and Nazario corpora" bash data/download_email_corpora.sh $MAIL
  step "build the email corpus" "$PYTHON" -m eval_detector.fusion.build_email_corpus --mail-dir $MAIL \
    --out "$RUN/email_corpus.jsonl" --phishing phishing0.mbox phishing1.mbox phishing2.mbox
  cmp -s "$RUN/email_corpus.jsonl" $SAVED/email_corpus.jsonl && log "corpus is identical to the paper's" \
    || die "rebuilt corpus differs from $SAVED/email_corpus.jsonl"

  serve_model qwen3_1.7b_psyscam_romance_ephishllm:latest
  step "score the corpus with ScamBridge ($LLM)" "$PYTHON" -m eval_detector.fusion.run_spade_email \
    --llm "$LLM" --corpus "$RUN/email_corpus.jsonl" --out "$RUN/email_scores.jsonl" --workers "$WORKERS" \
    ${LIMIT:+--limit "$LIMIT"}
  stop_model
  ARGS=(--corpus "$RUN/email_corpus.jsonl" --scores "$RUN/email_scores.jsonl" --scores-src rerun)

  if [[ ${WITH_TEACHER:-0} == 1 ]]; then
    serve_model gpt-oss:120b
    step "read claimed brands with gpt-oss-120b (Phishpedia)" "$PYTHON" -m eval_detector.fusion.phishpedia_brands \
      --llm "$LLM" --corpus "$RUN/email_corpus.jsonl" --out "$RUN/phishpedia_brands.jsonl" --workers "$WORKERS"
    stop_model
    ARGS+=(--brands "$RUN/phishpedia_brands.jsonl" --brands-src rerun)
  fi
fi

step "Tables 10, 17, 18, 19 and the in-text numbers" "$PYTHON" -m eval_detector.fusion.table10_pilfer_fusion "${ARGS[@]}" \
  --out "$OUT_DIR/table10_pilfer_fusion/summary.json"
