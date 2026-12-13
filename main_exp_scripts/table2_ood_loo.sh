#!/usr/bin/env bash
# Table 2 (RQ1, OOD leave-one-out): F1 of the teacher, SVM, RoBERTa, and the zero-shot, Vanilla FT and ScamBridge small
# models on each dataset held out of training (PsyScam 729, EPhishLLM 500, Romance 500 test messages), plus the numbers
# of Section "Cross-Domain Generalization" (ScamBridge beats Vanilla FT in 7 of 9 cells by 19.9 points on average; the
# same number is in the abstract, introduction and conclusion). Prints the table.
#
#   saved  (default) rescore the paper's saved outputs. CPU, ~5 s, <0.5 GB RAM, no disk.
#   rerun  regenerate the 27 small-model cells into $OUT_DIR/runs/table2_{psyscam,ephishllm,romance} and test the released
#          SVM and RoBERTa models (Hugging Face ZhiqiEliWang/scambridge-non-llm-baselines) into
#          $OUT_DIR/runs/table2_non_llm, then rescore. One GPU with ~8 GB; ~7 h with Ollama at the paper's decode speed
#          (~5 M generated tokens at ~200 tokens/s, less with concurrent requests); ~55 GB of checkpoints (21 models),
#          ~100 MB of outputs. The non-LLM models take ~2 min and ~2 GB RAM on CPU or GPU and ~1.5 GB of disk.
#          The teacher column reruns only with WITH_TEACHER=1 (gpt-oss-120b, ~65 GB GPU memory, ~3 h); otherwise it
#          is rescored from the saved outputs (column "src").
#          --retrain  train SVM and RoBERTa from scratch instead of downloading them (SVM: ~15 s each on CPU, and
#          reproduces the saved predictions exactly; RoBERTa: ~5 min each on one GPU, ~1 h on CPU).
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
RETRAIN=0
for arg in "${EXTRA_ARGS[@]}"; do
  [[ $arg == --retrain ]] && RETRAIN=1 || die "unknown option $arg"
done

DATASETS=(psyscam:psyscam_1458 ephishllm:ephishllm_1000 romance:romance_scams_1000)
NON_LLM=(svm_romance_ephishllm_to_psyscam svm_psyscam_romance_to_ephishllm svm_psyscam_ephishllm_to_romance
         roberta_romance_ephishllm_to_psyscam roberta_psyscam_romance_to_ephishllm roberta_psyscam_ephishllm_to_romance)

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
    step "download the released SVM and RoBERTa models" "$HF" download \
      ZhiqiEliWang/scambridge-non-llm-baselines --local-dir "$BASELINES" --quiet
    for run in "${NON_LLM[@]}"; do
      step "test the released $run" non_llm "$run" load_model="$BASELINES/$run"
    done
  fi
  RUNS=(--runs "$OUT_DIR/runs")
fi

step "Table 2 and the numbers in its text" "$PYTHON" -m eval_detector.table2_ood --table 2 "${RUNS[@]}"
