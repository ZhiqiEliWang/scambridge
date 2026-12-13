#!/usr/bin/env bash
# Table 12: paraphrasing, PT suppression and newer-generation attacks. Reruns require vLLM.
# --regenerate-attacks rebuilds attack sets; WITH_TEACHER=1 re-judges saved rewrites.
# --limit applies to detector evaluation, not attack generation. --dry-run prints commands.
BACKEND=${BACKEND:-vllm}
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"
parse_args "$@"
REGEN=0 DRY=0
for arg in "${EXTRA_ARGS[@]}"; do
  case $arg in
    --regenerate-attacks) REGEN=1 ;;
    --dry-run) DRY=1 ;;
    *) die "unknown option $arg" ;;
  esac
done

SAVED=results/evals/adversarial
require $SAVED/attacks/{paraphrase,pt_suppression,new_llm_ephishllm}.jsonl $SAVED/judge/{paraphrase,pt_suppression}.jsonl \
  $SAVED/preds/qwen3_1.7b_c8_{original,paraphrase,pt_suppression}.jsonl \
  $SAVED/preds/qwen3_1.7b_loo_c8_{ephishllm,new_llm_ephishllm}.jsonl

# dry <command...>: run it, or with --dry-run print it
dry() { if (( DRY )); then printf '%q ' "$@"; echo; else "$@"; fi; }

RUN=$OUT_DIR/runs/evasion_attacks
ARGS=()
if [[ $MODE == rerun ]]; then
  [[ $BACKEND == vllm ]] || die "the ScamBridge 1.7B detectors here are LoRA adapters, which only the vLLM backend serves; use --backend vllm"
  ATTACKS=$SAVED/attacks
  if (( REGEN )); then
    (( DRY )) && log "dry run: would serve Qwen/Qwen3.6-27B" \
      || serve_hf attacker Qwen/Qwen3.6-27B --max-model-len 8192 --language-model-only
    step "rewrite the PsyScam test set (paraphrasing, PT suppression)" dry "$PYTHON" -m eval_detector.adversarial.attacks \
      --base-url "$VLLMSERVER_BASE_URL" --model attacker --root "$RUN" --concurrency "$WORKERS"
    step "rerun the EPhishLLM generation pipeline" dry "$PYTHON" -m eval_detector.adversarial.new_llm_ephishllm generate \
      --base-url "$VLLMSERVER_BASE_URL" --model attacker --root "$RUN" --concurrency "$WORKERS"
    stop_model
    ATTACKS=$RUN/attacks
  fi
  if (( REGEN )) || [[ ${WITH_TEACHER:-0} == 1 ]]; then
    (( DRY )) && log "dry run: would serve gpt-oss:120b" || serve_model gpt-oss:120b
    step "judge the rewrites (gpt-oss-120b)" dry "$PYTHON" -m eval_detector.adversarial.judge \
      --base-url "$VLLMSERVER_BASE_URL" --model gpt-oss:120b --attacks "$ATTACKS" --root "$RUN" --concurrency "$WORKERS"
    if (( REGEN )); then
      step "judge the newer-generation emails and sample the set (gpt-oss-120b)" dry "$PYTHON" -m \
        eval_detector.adversarial.new_llm_ephishllm judge --base-url "$VLLMSERVER_BASE_URL" --model gpt-oss:120b \
        --root "$RUN" --concurrency "$WORKERS"
    fi
    stop_model
  fi

  if (( DRY )); then
    log "dry run: detector runs skipped; the table below is the saved one"
  else
    serve_lora qwen3:1.7b-fp16 qwen3_1.7b_c8 qwen3_1.7b_loo_c8
    step "ScamBridge 1.7B (in domain) on the original and rewritten PsyScam messages" "$PYTHON" -m \
      eval_detector.adversarial.evaluate --base-url "$VLLMSERVER_BASE_URL" --detector qwen3_1.7b_c8 \
      --sets original paraphrase pt_suppression --attacks "$ATTACKS" --out "$RUN/preds" --concurrency "$WORKERS" \
      ${LIMIT:+--limit "$LIMIT"}
    step "ScamBridge 1.7B (EPhishLLM held out) on EPhishLLM and the newer-generation emails" "$PYTHON" -m \
      eval_detector.adversarial.evaluate --base-url "$VLLMSERVER_BASE_URL" --detector qwen3_1.7b_loo_c8 \
      --sets ephishllm new_llm_ephishllm --attacks "$ATTACKS" --out "$RUN/preds" --concurrency "$WORKERS" \
      ${LIMIT:+--limit "$LIMIT"}
    stop_model
    ARGS=(--runs "$RUN")
  fi
fi

step "evasion attacks table" "$PYTHON" -m eval_detector.adversarial.table "${ARGS[@]}"
