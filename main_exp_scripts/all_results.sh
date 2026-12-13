#!/usr/bin/env bash
# Run every table and figure script, one status line each; the output of each is in <out>/logs/<script>.log.
#   bash main_exp_scripts/all_results.sh [options]   options are passed to every script; default: saved mode,
#                                                     CPU only, ~1-2 min in total
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
parse_args "$@"
(( ${#EXTRA_ARGS[@]} == 0 )) || die "unknown option: ${EXTRA_ARGS[*]}"
if (( SCAMBRIDGE_WITH_ROMANCE )); then
  log "Full evaluation includes the Romance benchmark."
else
  log "Public evaluation omits Romance in Figures 2 and 10, Table 2 and Appendix H. Some retained checkpoints trained on Romance."
fi
status=0
passed=0
failed=()
for s in fig2_pt_distribution table1_detection fig3_commercial_pt_prompt fig5_pt_reasoning fig6_precision_recall table2_ood_loo \
         table3_ood_failure_modes table8_explainer_quality table9_deployability table10_pilfer_fusion \
         distillation_ablation evasion_attacks low_pt_fn on_device_deployment table16_smishx user_study; do
  start=$SECONDS
  child_log="$OUT_DIR/logs/$s.log"
  if REPRO_CAPTURED=1 bash "$ROOT/main_exp_scripts/$s.sh" "$@" > "$child_log" 2>&1; then
    r=done
    passed=$((passed + 1))
  else
    rc=$?
    r=FAILED
    status=1
    failed+=("$s")
  fi
  printf '%-28s %-7s %4ss\n' "$s" "$r" $((SECONDS - start))
  if [[ $r == FAILED ]]; then
    printf '  Exit: %s; log: %s\n' "$rc" "$child_log"
    tail -n 12 "$child_log" | sed 's/^/  /'
    printf '  Rerun after fixing: bash %q' "$ROOT/main_exp_scripts/$s.sh"
    for arg in "$@"; do printf ' %q' "$arg"; done
    printf '\n'
  fi
done
printf '\nSummary: %s passed, %s failed.\n' "$passed" "${#failed[@]}"
if (( status != 0 )); then
  printf 'Failed scripts: %s\n' "${failed[*]}"
  echo "Fix the errors above, then rerun those scripts with the same options."
fi
echo "Logs: $OUT_DIR/logs/; figures and summaries: $OUT_DIR/<script>/"
exit $status
