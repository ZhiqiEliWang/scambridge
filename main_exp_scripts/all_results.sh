#!/usr/bin/env bash
# Run every table and figure script, one status line each; the output of each is in <out>/logs/<script>.log.
#   bash main_exp_scripts/all_results.sh [options]   options are passed to every script; default: saved mode,
#                                                     CPU only, ~1-2 min in total
cd "$(dirname "${BASH_SOURCE[0]}")"
status=0 out=${OUT_DIR:-outputs}
args=("$@"); for i in "${!args[@]}"; do [[ ${args[$i]} == --out ]] && out=${args[$((i + 1))]}; done
for s in fig2_pt_distribution table1_detection fig3_commercial_pt_prompt fig5_pt_reasoning table2_ood_loo \
         table3_ood_failure_modes table10_pilfer_fusion distillation_ablation evasion_attacks \
         on_device_deployment user_study; do
  start=$SECONDS
  if bash "$s.sh" "$@" > /dev/null 2>&1; then r=done; else r=FAILED; status=1; fi
  printf '%-28s %-7s %4ss\n' "$s" "$r" $((SECONDS - start))
done
echo "full output: $out/logs/<script>.log; figures: $out/<script>/"
exit $status
