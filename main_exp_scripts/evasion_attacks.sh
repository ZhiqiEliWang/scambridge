#!/usr/bin/env bash
# Appendix table "F1 of ScamBridge 1.7B under evasion attacks" and the F1 changes quoted in the "Threat Model and
# Evasion" paragraph of the evaluation: ScamBridge 1.7B on PsyScam test messages rewritten by Qwen3.6-27B
# (paraphrasing, PT suppression; rewrites a gpt-oss-120b judge kept), and on EPhishLLM's generation pipeline rerun by
# Qwen3.6-27B (newer generation), each against the same detector on the original messages (eval_detector/adversarial).
# The detectors are the distillation ablation's Qwen3-1.7B ScamBridge adapters (distillation_ablation.sh):
# qwen3_1.7b_c8 (trained on PsyScam) for the PsyScam rewrites, qwen3_1.7b_loo_c8 (EPhishLLM held out) for newer
# generation.
#
#   saved  (default) rescore the saved outputs in results/evals/adversarial/. CPU, ~2 s, <0.3 GB RAM, no disk.
#   rerun  serve the two released adapters (Hugging Face ZhiqiEliWang/scambridge-ablation-adapters, 70 MB each;
#          retrained ones in $LOCAL_MODELS are used if present) on Qwen3-1.7B with vLLM (--backend vllm, the default
#          here; Ollama does not serve these adapters), run them on the original messages and the saved attack sets
#          (results/evals/adversarial/attacks) into $OUT_DIR/runs/evasion_attacks/preds/, then recompute. One GPU
#          with ~12 GB; ~30 min with WORKERS=8 on one RTX PRO 6000, estimated from --limit 20 (measured: 1.3 min);
#          ~4 GB base model, ~15 MB of outputs.
#          --limit N scores the first N PsyScam test messages (original and rewritten) and the first N of each
#          EPhishLLM set.
#          WITH_TEACHER=1 also re-judges the saved paraphrasing and PT-suppression rewrites with gpt-oss-120b
#          (~65 GB GPU memory, ~10 min) into $OUT_DIR/runs/evasion_attacks/judge/.
#          --regenerate-attacks  first regenerate all attack sets into $OUT_DIR/runs/evasion_attacks/: Qwen3.6-27B
#          (Hugging Face Qwen/Qwen3.6-27B, ~55 GB of weights, ~70 GB GPU memory) rewrites the 729 PsyScam test
#          messages and reruns the EPhishLLM generation pipeline (~3,000 emails), then gpt-oss-120b judges them;
#          ~2-3 h with WORKERS=64. --limit does not apply to the generation.
#          --dry-run  print the generation and judge commands and skip the GPU steps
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
