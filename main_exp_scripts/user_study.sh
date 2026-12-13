#!/usr/bin/env bash
# User-study tables, figures and statistical tests from released participant responses.
# Both modes reanalyze the same human data.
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
