#!/usr/bin/env bash
# Appendix table "Ablation of distillation components" and the F1 changes in the paragraph after it: Qwen3-0.6B
# trained on PsyScam + Romance and tested on the 500 EPhishLLM test messages (held out), changing one distillation
# component at a time (eval_detector/ablation/held_out). Also prints the in-domain ablation (Qwen3-1.7B trained and
# tested on PsyScam, ScamBridge vs generic reasoning without PTs; eval_detector/ablation/in_domain), whose ScamBridge
# adapter is the in-domain detector of evasion_attacks.sh.
#
#   saved  (default) rescore the saved outputs in results/evals/ablation/. CPU, ~2 s, <0.3 GB RAM, no disk.
#   rerun  serve the released LoRA adapters (Hugging Face ZhiqiEliWang/scambridge-ablation-adapters, 40 MB per
#          0.6B and 70 MB per 1.7B adapter) on the Qwen3 base model with vLLM (--backend vllm, the default here;
#          Ollama does not serve these adapters), score the test sets into
#          $OUT_DIR/runs/distillation_ablation/{held_out,in_domain}/, then recompute. One GPU with ~8 GB;
#          ~25 min with WORKERS=8 on one RTX PRO 6000, estimated from --limit 20 (measured: 3.2 min, of which ~2.3 min
#          is vLLM startup); ~5 GB of base models, ~20 MB of outputs.
#          --setting held_out|in_domain  only one of the two settings (default: both)
#          --retrain  first rebuild the training sets (from data/download_training_data.sh and the teacher runs in
#          data/fine_tuning_data/ablation/teacher/) and retrain the adapters with the paper's LLaMA-Factory env
#          (bash setup.sh --train) into $LOCAL_MODELS/<adapter>/ (default models/retrained/), which the evaluation
#          then serves instead of the released ones: held out, the seven Qwen3-0.6B adapters plus Qwen3-1.7B loo_c8
#          (the held-out detector of evasion_attacks.sh); in domain, Qwen3-1.7B c8 and c3. ~5-15 min each on one
#          GPU with ~40 GB; retrained adapters differ from the released ones by GPU nondeterminism.
#          WITH_TEACHER=1 (with --retrain) regenerates those teacher runs (gpt-oss-120b on vLLM, ~65 GB GPU memory,
#          ~1 h with WORKERS=64) into $OUT_DIR/runs/distillation_ablation/teacher/ instead of reading them.
#          --dry-run  print the teacher and training commands and skip the GPU steps
BACKEND=${BACKEND:-vllm}
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
SETTINGS=(held_out in_domain) RETRAIN=0 DRY=0
set -- "${EXTRA_ARGS[@]}"
while [[ $# -gt 0 ]]; do
  case $1 in
    --setting) [[ $2 == held_out || $2 == in_domain ]] || die "--setting must be held_out or in_domain"
               SETTINGS=("$2"); shift 2 ;;
    --retrain) RETRAIN=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done

SAVED=results/evals/ablation
# per setting: base model, test set, evaluated adapters, adapters trained (with --retrain), teacher runs they need
declare -A BASE=([held_out]=qwen3:0.6b-fp16 [in_domain]=qwen3:1.7b-fp16)
declare -A TEST=([held_out]=ephishllm [in_domain]=psyscam)
declare -A EVAL=([held_out]="qwen3_0.6b_loo_c8 qwen3_0.6b_loo_c6 qwen3_0.6b_loo_c7 qwen3_0.6b_loo_c5 qwen3_0.6b_loo_c4
qwen3_0.6b_loo_c2 qwen3_0.6b_loo_c1" [in_domain]="qwen3_1.7b_c8 qwen3_1.7b_c3")
declare -A TRAIN=([held_out]="${EVAL[held_out]} qwen3_1.7b_loo_c8" [in_domain]="${EVAL[in_domain]}")
declare -A TEACHER=([held_out]="norules:psyscam norules:romance" [in_domain]="generic:psyscam")

for s in "${SETTINGS[@]}"; do
  for a in ${EVAL[$s]}; do require "$SAVED/$s/$a.jsonl"; done
done

# dry <command...>: run it, or with --dry-run print it
dry() { if (( DRY )); then printf '%q ' "$@"; echo; else "$@"; fi; }

RUN=$OUT_DIR/runs/distillation_ablation
if [[ $MODE == rerun ]]; then
  [[ $BACKEND == vllm ]] || die "the ablation detectors are LoRA adapters, which only the vLLM backend serves here; use --backend vllm"
  if (( RETRAIN )); then
    TEACHER_DIR=data/fine_tuning_data/ablation/teacher
    runs=(); for s in "${SETTINGS[@]}"; do runs+=(${TEACHER[$s]}); done
    if [[ ${WITH_TEACHER:-0} == 1 ]]; then
      TEACHER_DIR=$RUN/teacher
      (( DRY )) && log "dry run: would serve gpt-oss:120b" || serve_model gpt-oss:120b
      for r in "${runs[@]}"; do
        step "teacher run ${r%:*} on the ${r#*:} training split (gpt-oss-120b)" dry "$PYTHON" -m eval_detector.ablation.teacher \
          --run "${r%:*}" --dataset "${r#*:}" --base-url "$VLLMSERVER_BASE_URL" --model gpt-oss:120b \
          --out-dir "$TEACHER_DIR" --concurrency "$WORKERS"
      done
      stop_model
    else
      for r in "${runs[@]}"; do
        f=$TEACHER_DIR/${r%:*}.jsonl
        [[ ${r#*:} == romance ]] && f=$TEACHER_DIR/${r%:*}_romance.jsonl
        [[ -f $f ]] || die "missing teacher run $f; run bash data/download_training_data.sh or regenerate it with WITH_TEACHER=1"
      done
    fi
    require data/fine_tuning_data/distillation_sft_mixture_v1/dataset_info.json \
      data/fine_tuning_data/distillation_sft_mixture_v1_no_filter/dataset_info.json
    step "build the ablation training sets" dry "$PYTHON" -m eval_detector.ablation.build_datasets \
      --teacher-dir "$TEACHER_DIR" --out "$RUN/train_data"
    for s in "${SETTINGS[@]}"; do
      for a in ${TRAIN[$s]}; do
        step "train $a" env CUDA_VISIBLE_DEVICES="$GPU" DRY_RUN=$DRY \
          bash eval_detector/ablation/train_lora.sh "$a" "$RUN/train_data" "$OUT_DIR/train/$a"
        if (( ! DRY )); then
          mkdir -p "$LOCAL_MODELS/$a"
          cp "$OUT_DIR/train/$a"/adapter_{config.json,model.safetensors} "$LOCAL_MODELS/$a/"
        fi
      done
    done
  fi

  if (( DRY )); then
    log "dry run: evaluation skipped; the tables below are the saved ones"
  else
    for s in "${SETTINGS[@]}"; do
      serve_lora "${BASE[$s]}" ${EVAL[$s]}
      for a in ${EVAL[$s]}; do
        step "score ${TEST[$s]} with $a" "$PYTHON" -m eval_detector.ablation.evaluate --base-url "$VLLMSERVER_BASE_URL" \
          --adapter "$a" --test "${TEST[$s]}" --out "$RUN/$s/$a.jsonl" --concurrency "$WORKERS" ${LIMIT:+--limit "$LIMIT"}
      done
      stop_model
    done
  fi
fi

for s in "${SETTINGS[@]}"; do
  ARGS=(); [[ $MODE == rerun && -d $RUN/$s ]] && ARGS=(--runs "$RUN/$s")
  step "distillation ablation, ${s/_/-}" "$PYTHON" -m "eval_detector.ablation.$s.table" "${ARGS[@]}"
done
