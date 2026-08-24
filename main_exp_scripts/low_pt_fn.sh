#!/usr/bin/env bash
# Low-PT false-negative analysis (rebuttal: "scams with few PTs may be missed").
#
# Regenerates every artifact for the experiment into a single directory.
# Reads existing detector outputs under results/evals/ -- no model inference,
# so a full run takes a couple of minutes.
#
#   bash main_exp_scripts/low_pt_fn.sh [OUTPUT_DIR]
#
# Outputs land in results/evals/low_pt_fn/ by default:
#   fnr/*        FNR segmented by PT count, per dataset and per band definition
#   reasoning/*  what the detector reasons about when PTs are scarce
#   INDEX.md     what each file shows
#
# Each analysis writes a .json (every number) and .pdf figures. The tables and
# qualitative cases print to stdout -- redirect if you want them on disk:
#
#   bash main_exp_scripts/low_pt_fn.sh 2>&1 | tee low_pt_fn.log

set -euo pipefail

OUT_DIR="${1:-results/evals/low_pt_fn}"
FNR_DIR="$OUT_DIR/fnr"
REASON_DIR="$OUT_DIR/reasoning"

ID_DIR="results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
LOO_PSYSCAM="results/evals/loo/performance_psyscam_1458"

SPADE_17B="student-after-fine-tuning-ID (qwen3:1.7b)"
SPADE_06B="student-after-fine-tuning-ID (qwen3:0.6b)"

mkdir -p "$FNR_DIR" "$REASON_DIR"

echo "==> FNR by PT count"

# --- PsyScam, in-distribution run --------------------------------------------
# (1) human PT annotations: the model-independent split, primary evidence
python -m eval_detector.fn_by_pt_count --preset id --pt-source gt \
    --dataset-label PsyScam --results-dir "$ID_DIR" \
    --output-dir "$FNR_DIR" --output-prefix psyscam_id__bands_human

# --- Leave-one-out run --------------------------------------------------------
# (2) PsyScam LOO: PT-guided FT vs label-only FT on identical data, human bands
python -m eval_detector.fn_by_pt_count --preset loo --pt-source gt \
    --dataset-label PsyScam-LOO --results-dir "$LOO_PSYSCAM" \
    --output-dir "$FNR_DIR" --output-prefix psyscam_loo__bands_human

# Band definitions other than the human annotations (teacher / SPADE's own /
# self) are deliberately not run here: the extractor and the verdict come from
# one forward pass, so those splits do not answer the reviewer's question. See
# REPORT.md, "Not included and why".

echo "==> Reasoning-trace analysis"

python -m eval_detector.low_pt_reasoning --pt-source gt \
    --detector-name "$SPADE_17B" --results-dir "$ID_DIR" \
    --output-dir "$REASON_DIR" --output-prefix psyscam__spade1.7b__bands_human

python -m eval_detector.low_pt_reasoning --pt-source gt \
    --detector-name "$SPADE_06B" --results-dir "$ID_DIR" \
    --output-dir "$REASON_DIR" --output-prefix psyscam__spade0.6b__bands_human

# Synthesis document lives with the artifacts it cites.
if [ -f results/evals/rebuttal_low_pt_false_negatives.md ]; then
    cp results/evals/rebuttal_low_pt_false_negatives.md "$OUT_DIR/REPORT.md"
fi

echo
echo "Done. Artifacts in $OUT_DIR"
find "$OUT_DIR" -type f | sort
