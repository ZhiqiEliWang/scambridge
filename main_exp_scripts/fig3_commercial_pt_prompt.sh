#!/usr/bin/env bash
# Figure 3: plain vs. PT-guided commercial prompts and paired bootstrap tests.
# Rerunning API calls requires WITH_API=1 and API keys.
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
