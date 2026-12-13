#!/usr/bin/env bash
# Table 13: false negatives by human-annotated PT count, plus reasoning-trace analyses.
# Reads saved predictions; both modes use the same data.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"
(( ${#EXTRA_ARGS[@]} == 0 )) || die "unexpected argument: ${EXTRA_ARGS[*]}. Use --out DIR to set the output directory."
OUT="$OUT_DIR/low_pt_fn"
FNR_DIR="$OUT/fnr"
REASON_DIR="$OUT/reasoning"
[[ $MODE == rerun ]] && log "low-PT analysis uses the released predictions and human PT annotations"

ID_DIR="results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
LOO_PSYSCAM="results/evals/loo/performance_psyscam_1458"

mkdir -p "$FNR_DIR" "$REASON_DIR"

echo "==> FNR by PT count"

"$PYTHON" -m eval_detector.fn_by_pt_count --preset id --pt-source gt \
    --dataset-label PsyScam --results-dir "$ID_DIR" \
    --output-dir "$FNR_DIR" --output-prefix psyscam_id__bands_human

"$PYTHON" -m eval_detector.fn_by_pt_count --preset loo --pt-source gt \
    --dataset-label PsyScam-LOO --results-dir "$LOO_PSYSCAM" \
    --output-dir "$FNR_DIR" --output-prefix psyscam_loo__bands_human

# Use human PT annotations so the bands are independent of detector predictions.
echo "==> Reasoning-trace analysis"

for size in 1.7b 0.6b; do
    "$PYTHON" -m eval_detector.low_pt_reasoning --pt-source gt \
        --detector-name "student-after-fine-tuning-ID (qwen3:$size)" --results-dir "$ID_DIR" \
        --output-dir "$REASON_DIR" --output-prefix "psyscam__scambridge${size}__bands_human"
done
