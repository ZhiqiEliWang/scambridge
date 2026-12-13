#!/usr/bin/env bash
# User study (RQ2, Section "Effectiveness: User Study" and Appendix sections "Between-Condition Analysis",
# "Subgroup Analysis" and "User Study Supplementary"): every user-study number, table and figure of the paper.
# Recomputes them from the 196 participants' jsPsych logs in user_study/user_study_data_hashed/ (Prolific IDs replaced
# by keyed hashes; no analysis uses them) and prints the Study Design stimulus counts and PT shares, the trial count
# and PT accuracies quoted in the abstract, introduction and conclusion, the mean pay and completion time, recruitment
# counts, Tables 4 and 21 (demographics), Table 5 (paired t-tests and the trial-level logistic mixed-effects DiD),
# Table 6 (FPR/FNR), the response-time paragraph, the subgroup analysis, Table 7 (confidence), the Likert and
# preference results, Table 20 with the GEE sensitivity analysis, and the longest evaluation message. Writes
# Figures 8, 9 and 11 to $OUT_DIR/user_study/ (fig8_likert_summary.pdf, fig9_preference_overall.pdf,
# fig11_subgroup_accuracy_changes.pdf).
#
#   saved  (default) CPU only, ~15 s with 4 BLAS threads (~30 s with 1), ~0.4 GB RAM, <1 MB of output.
#   rerun  same as saved: the user study is human data, so there are no model outputs to regenerate.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"

[[ $MODE == rerun ]] && log "the user study has no rerun mode; recomputing from the saved responses"
# The analyses are small; more BLAS threads only add contention on a shared machine. Results do not depend on it.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

require user_study/user_study_data_hashed data/hybrid_data/clean_psyscam_hybrid.jsonl \
  user_study/scam_ham_200_explanations_gpt-5.jsonl

step "user-study tables, in-text numbers and Figures 8, 9, 11" \
  "$PYTHON" -m user_study.analysis --fig-dir "$OUT_DIR/user_study"
