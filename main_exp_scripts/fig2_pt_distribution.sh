#!/usr/bin/env bash
# Figure 2 (Section "Motivation Study", PT distribution by scenario): number of PTs the teacher (gpt-oss-120b) identifies
# per message, for the scam and benign messages of PsyScam, EPhishLLM and Romance (train + test), with the class means;
# Appendix Figure 10 (messages containing each PT) with the PT shares; and the test-set sizes and median message
# lengths of Section 4.1. Prints the numbers and writes
# $OUT_DIR/fig2_pt_distribution/{all_datasets_pt_count_distribution,per_pt_counts}.pdf.
#
#   saved  (default) recount the teacher's saved annotations. CPU, ~5 s, <0.5 GB RAM, <1 MB of outputs.
#   rerun  same as saved. Both figures describe the teacher's PT annotations of the datasets (the teacher outputs that
#          ScamBridge is distilled from), not a model result; regenerating them means rerunning gpt-oss-120b on all
#          3,458 train and test messages (~65 GB GPU memory), which this script does not do.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"

OUT="$OUT_DIR/fig2_pt_distribution"
require data/fine_tuning_data/distillation_sft_mixture_v1_no_filter/v1_mixture_{psyscam,ephishllm,romance}.json \
  data/eval_datasets/{psyscam_hybrid_1458,ephishllm_english_1000,romance_scams_1000}/{train,test}.jsonl \
  results/evals/ID_performance_fine_tun_vs_non_finetune_{psyscam_hybrid_1458,ephishllm_1000,romance_scams_1000}/teacher-model_gpt-oss_120b.jsonl
[[ $MODE == rerun ]] && log "rerun mode: Figures 2 and 10 are recounted from the teacher's saved annotations (see the header)"

step "Figure 2, its class means, and the Section 4.1 test sets" "$PYTHON" -m eval_detector.fig2_pt_distribution --out "$OUT"
step "Appendix Figure 10 and its PT shares" "$PYTHON" -m eval_detector.fig10_per_pt_counts --out "$OUT"
