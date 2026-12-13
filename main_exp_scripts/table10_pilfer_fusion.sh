#!/usr/bin/env bash
# Tables 10, 17 and 18, plus feature availability in Appendix H.
# Reruns rebuild the email corpus and score it. WITH_TEACHER=1 also regenerates brand reads.
# --limit requires at least 20 emails for five-fold evaluation.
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
  step "score the corpus with ScamBridge ($LLM)" "$PYTHON" -m eval_detector.fusion.run_scambridge_email \
    --llm "$LLM" --corpus "$RUN/email_corpus.jsonl" --out "$RUN/email_scores.jsonl" --workers "$WORKERS" \
    ${LIMIT:+--limit "$LIMIT"}
  stop_model
  ARGS=(--corpus "$RUN/email_corpus.jsonl" --scores "$RUN/email_scores.jsonl")

  if [[ ${WITH_TEACHER:-0} == 1 ]]; then
    serve_model gpt-oss:120b
    step "read claimed brands with gpt-oss-120b (Phishpedia)" "$PYTHON" -m eval_detector.fusion.phishpedia_brands \
      --llm "$LLM" --corpus "$RUN/email_corpus.jsonl" --out "$RUN/phishpedia_brands.jsonl" --workers "$WORKERS"
    stop_model
    ARGS+=(--brands "$RUN/phishpedia_brands.jsonl")
  fi
fi

step "Table 10 and Appendix H (Tables 17 and 18, feature availability)" "$PYTHON" -m eval_detector.fusion.table10_pilfer_fusion "${ARGS[@]}" \
  --out "$OUT_DIR/table10_pilfer_fusion/summary.json"
