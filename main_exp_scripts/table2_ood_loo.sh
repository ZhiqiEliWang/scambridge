#!/usr/bin/env bash
# Table 2: leave-one-dataset-out detection.
# --retrain trains SVM/RoBERTa instead of downloading their released checkpoints.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
RETRAIN=0
for arg in "${EXTRA_ARGS[@]}"; do
  [[ $arg == --retrain ]] && RETRAIN=1 || die "unknown option $arg"
done

DATASETS=(psyscam:psyscam_1458 ephishllm:ephishllm_1000)
SPLITS=(romance_ephishllm_to_psyscam psyscam_romance_to_ephishllm)
if (( SCAMBRIDGE_WITH_ROMANCE )); then
  DATASETS+=(romance:romance_scams_1000)
  SPLITS+=(psyscam_ephishllm_to_romance)
elif (( RETRAIN )); then
  die "Table 2 baseline retraining needs --with-romance. Omit --retrain to evaluate the released checkpoints."
fi
NON_LLM=()
for split in "${SPLITS[@]}"; do NON_LLM+=("svm_$split" "roberta_$split"); done
log "The fine-tuned checkpoints tested on PsyScam and EPhishLLM were trained with Romance."

for d in "${DATASETS[@]}"; do
  require "config/evals/loo_performance_${d#*:}.yaml" "results/evals/loo/performance_${d#*:}"
done
for run in "${NON_LLM[@]}"; do require "results/non_llm_ood/$run"; done

# eval_detector/non_llm_methods.py <config> [overrides...]: one SVM/RoBERTa run, written to $NL/<config>
non_llm() {
  local run=$1; shift
  CUDA_VISIBLE_DEVICES=$GPU "$PYTHON" -m eval_detector.non_llm_methods --config-name="$run" \
    output_directory="$NL/$run" hydra.run.dir="$NL/.hydra" hydra.output_subdir=null \
    ${LIMIT:+test=true test_samples=$LIMIT} "$@"
}

RUNS=()
if [[ $MODE == rerun ]]; then
  for d in "${DATASETS[@]}"; do
    step "rerun the Table 2 models on ${d%%:*} (teacher only with WITH_TEACHER=1)" run_eval \
      "loo_performance_${d#*:}.yaml" "$OUT_DIR/runs/table2_${d%%:*}" \
      '^(teacher-model|student-w-vanilla-prompt|student-after-vanilla-fine-tuning-OOD|student-after-fine-tuning-OOD) \('
  done

  "$PYTHON" -c "import nltk, torch, transformers" 2>/dev/null \
    || die "SVM/RoBERTa need nltk, torch and transformers in $PYTHON (run: bash setup.sh --baselines)"
  NL="$OUT_DIR/runs/table2_non_llm"
  if (( RETRAIN )); then
    for run in "${NON_LLM[@]}"; do
      step "train and test $run" non_llm "$run" model_save_dir="$NL/models"
    done
  else
    BASELINES="$MODELS_DIR/non_llm_baselines"
    patterns=()
    for run in "${NON_LLM[@]}"; do patterns+=("$run/*"); done
    step "download the released SVM and RoBERTa models" "$HF" download \
      ZhiqiEliWang/scambridge-non-llm-baselines --local-dir "$BASELINES" --quiet --include "${patterns[@]}"
    for run in "${NON_LLM[@]}"; do
      step "test the released $run" non_llm "$run" load_model="$BASELINES/$run"
    done
  fi
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Table 2: leave-one-dataset-out detection" "$PYTHON" -m eval_detector.table2_ood --table 2 "${RUNS[@]}"
