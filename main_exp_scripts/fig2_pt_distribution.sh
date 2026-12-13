#!/usr/bin/env bash
# Figures 2 and 10: PT distributions from saved teacher annotations. CPU only.
# Rerun mode also uses the saved annotations.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"

OUT="$OUT_DIR/fig2_pt_distribution"
require data/fine_tuning_data/distillation_sft_mixture_v1_no_filter/v1_mixture_{psyscam,ephishllm}.json \
  data/eval_datasets/{psyscam_hybrid_1458,ephishllm_english_1000}/{train,test}.jsonl \
  results/evals/ID_performance_fine_tun_vs_non_finetune_{psyscam_hybrid_1458,ephishllm_1000}/teacher-model_gpt-oss_120b.jsonl
[[ $MODE == rerun ]] && log "rerun mode: Figures 2 and 10 are recounted from the teacher's saved annotations (see the header)"

step "Figure 2, its class means, and the Section 4.1 test sets" "$PYTHON" -m eval_detector.fig2_pt_distribution --out "$OUT"
step "Appendix Figure 10 and its PT shares" "$PYTHON" -m eval_detector.fig10_per_pt_counts --out "$OUT"
