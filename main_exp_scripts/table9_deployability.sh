#!/usr/bin/env bash
# Table 9: reported ranges, measured latency, training counts and cost inputs.
# --gpu-hour-usd RATE estimates rental cost assuming one GPU per recorded run.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"
RUNS=()
if [[ $MODE == rerun ]]; then
  step "remeasure server inference" bash "$ROOT/main_exp_scripts/table16_smishx.sh" \
    "$DATA_FLAG" --mode rerun --backend "$BACKEND" --gpu "$GPU" --out "$OUT_DIR" ${LIMIT:+--limit "$LIMIT"}
  RUNS=(--runs "$OUT_DIR/runs")
fi
require data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_psyscam.json
step "Table 9, latency evidence and training cost inputs" "$PYTHON" -m eval_detector.table9_deployability \
  --out "$OUT_DIR/table9_deployability" "${RUNS[@]}" "${EXTRA_ARGS[@]}"
step "on-device latency and memory evidence (saved measurements)" "$PYTHON" -m on_device.table
