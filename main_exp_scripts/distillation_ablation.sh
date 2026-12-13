#!/usr/bin/env bash
# Table 11: held-out and in-domain distillation ablations. Reruns require vLLM.
# --setting held_out|in_domain selects one setting; --retrain rebuilds and trains adapters.
# WITH_TEACHER=1 regenerates teacher inputs when retraining. --dry-run prints commands.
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

if (( RETRAIN && ! SCAMBRIDGE_WITH_ROMANCE )) && [[ " ${SETTINGS[*]} " == *" held_out "* ]]; then
  die "Held-out retraining needs --with-romance. Use --setting in_domain for public retraining or omit --retrain for the released adapters."
fi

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
    if (( ! SCAMBRIDGE_WITH_ROMANCE )); then bash data/download_training_data.sh; fi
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
