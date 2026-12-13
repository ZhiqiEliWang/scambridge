#!/usr/bin/env bash
# Table 8: explanation quality. Saved mode averages released metric scores.
# --rescore recomputes metrics; --mode rerun also generates explanations.
# Requires setup.sh --explainer-metrics for scoring. WITH_TEACHER=1 reruns detector inputs.
# ALIGNSCORE_CKPT, METRICS_PYTHON and METRICS_DEVICE override metric setup. --limit must be >=2.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
RESCORE=0
for arg in "${EXTRA_ARGS[@]}"; do
  [[ $arg == --rescore ]] && RESCORE=1 || die "unknown option $arg"
done
SAVED=results/evals/explainer_eval
SCORES=$SAVED
BASELINE_ARGS=()
if [[ $MODE == rerun || $RESCORE == 1 ]]; then
  [[ -z $LIMIT || $LIMIT -ge 2 ]] || die "--limit must be at least 2 for shuffled gold"
  if [[ -n ${METRICS_PYTHON:-} ]]; then
    METRICS=("$METRICS_PYTHON")
  elif [[ -x $ROOT/.venv-explainer-metrics/bin/python ]]; then
    METRICS=("$ROOT/.venv-explainer-metrics/bin/python")
  else
    die "metrics environment missing; run: bash setup.sh --explainer-metrics"
  fi
  "${METRICS[@]}" -c 'from eval_explainer.metric_compat import load_alignscore; load_alignscore(); import bert_score, spacy; spacy.load("en_core_web_sm")' \
    || die "metrics environment incomplete; run bash setup.sh --explainer-metrics"
  export ALIGNSCORE_CKPT=${ALIGNSCORE_CKPT:-$MODELS_DIR/metrics/AlignScore-large.ckpt}
  # The official, checksummed AlignScore release is a Lightning checkpoint containing Python metadata.
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  step "download/check AlignScore-large" bash eval_explainer/download_metrics.sh
  RUN=$OUT_DIR/runs/table8_explainer_quality
  [[ $MODE != rerun ]] && RUN=$RUN/rescore
  mkdir -p "$RUN"
  DETECTOR=$SAVED/ollama_gpt-oss_120b_detector_output.jsonl
  require "$DETECTOR" user_study/scam_ham_200_explanations_gpt-5.jsonl
  if [[ $MODE == rerun ]]; then
    if [[ ${WITH_TEACHER:-0} == 1 ]]; then
      serve_model gpt-oss:120b
      step "regenerate teacher inputs" "$PYTHON" -m eval_explainer.run_generation \
        --detector-only --detector_model "$LLM" --output_dir "$RUN" ${LIMIT:+--limit "$LIMIT"}
      DETECTOR=$RUN/${LLM//[\/:]/_}_detector_output.jsonl
      stop_model
    fi
    serve_model qwen3_0.6b_explainer:latest
    step "generate explanations" "$PYTHON" -m eval_explainer.run_generation \
      --explainer_model "$LLM" --detector_outputs "$DETECTOR" --output_dir "$RUN" ${LIMIT:+--limit "$LIMIT"}
    stop_model
  else
    cp "$SAVED/explanations.jsonl" "$RUN/explanations.jsonl"
  fi
  step "score explanations and both baselines" "${METRICS[@]}" -m eval_explainer.run_metrics \
    --output_dir "$RUN" --detector_outputs "$DETECTOR" --device "${METRICS_DEVICE:-cuda:$GPU}" \
    --eval_baselines ${LIMIT:+--limit "$LIMIT"}
  SCORES=$RUN
  BASELINE_ARGS=(--normalized-pt-keys)
fi
step "Table 8" "$PYTHON" -m eval_explainer.table8_quality --scores "$SCORES" "${BASELINE_ARGS[@]}" \
  --out "$OUT_DIR/table8_explainer_quality"
