#!/usr/bin/env bash
# Figure 3: F1 of five commercial model configurations (GPT-5.1 with and without reasoning, GPT-5-mini, Gemini-2.5-pro,
# Haiku-4.5) with the plain vs the PT-guided prompt on the 729 PsyScam test messages, and the paired bootstrap the text
# reports with it (PT gains significant in four of five configurations, +2.0 to +7.7 pp, p<=.03; GPT-5.1 with reasoning
# +0.5 pp, p=.50). Prints the plotted F1 values and the bootstrap, and writes
# $OUT_DIR/fig3_commercial_pt_prompt/proprietory_model_perf.pdf.
#
#   saved  (default) rescore the paper's saved API outputs. CPU, ~10 s, <1 GB RAM.
#   rerun  re-query the commercial APIs into $OUT_DIR/runs/fig3. Needs WITH_API=1 and OPENAI_API_KEY,
#          GEMINI_API_KEY and ANTHROPIC_API_KEY; without them every bar falls back to the saved outputs.
#          10 runs x 729 messages, ~4.4M input tokens; roughly US$30-60 at list prices and ~10-20 h sequential.
#          Model behavior behind these APIs changes over time, so rerun numbers can differ beyond sampling noise.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"

require config/evals/proprietary_models_psyscam_1458.yaml results/evals/proprietory_models/psyscam_1458

RUNS=()
if [[ $MODE == rerun ]]; then
  [[ ${WITH_API:-0} == 1 ]] || log "WITH_API is not 1: the commercial APIs are not re-queried; using the saved outputs"
  step "re-query the commercial models" run_eval proprietary_models_psyscam_1458.yaml "$OUT_DIR/runs/fig3" \
    '^(gpt-5\.1|gpt-5-mini|gemini-2\.5-pro|claude-haiku-4\.5)-'
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Figure 3 and the paired bootstrap" "$PYTHON" -m eval_detector.fig3_commercial_pt_prompt --out "$OUT_DIR/fig3_commercial_pt_prompt" "${RUNS[@]}"
