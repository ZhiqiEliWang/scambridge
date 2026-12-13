# Inference backends for rerun mode (Ollama or vLLM), fed from the released Hugging Face checkpoints.
# Source after common.sh.
#
# run_eval <config-name.yaml> <output_dir> [model-name-regex]
#   Runs eval_detector.performance with config/evals/<config-name.yaml> on $BACKEND and writes one
#   <model name>.jsonl per model into <output_dir>, with the same file names as the saved results.
#   Only models served locally are run: the teacher (gpt-oss:120b) only with WITH_TEACHER=1, and
#   commercial API models (openai/, gemini/, anthropic/) only with WITH_API=1.
#   Honors $GPU and $LIMIT. The optional regex keeps only config entries whose name matches it.
#   Resumable: rerunning skips messages already in <output_dir>.
#
# serve_model <ollama-tag>
#   Makes one model available on $BACKEND (downloading it from Hugging Face if needed) and sets
#   LLM to the model string LLM_Interface expects: "ollama/<tag>" or "vllmserver/<tag>".
#   Tags are the Ollama names used in config/evals, e.g. qwen3_1.7b_psyscam:latest or qwen3:0.6b-fp16.
# stop_model
#   Stops the server serve_model, serve_lora or serve_hf started (vLLM); a no-op for Ollama.
#
# serve_lora <base-tag> <adapter>...   (vLLM only)
#   Serves a base model (an Ollama tag of model_registry, e.g. qwen3:0.6b-fp16, loaded from its Hugging Face repo)
#   with LoRA adapters, each under its own model name, e.g. qwen3_0.6b_loo_c8. An adapter comes from
#   $LOCAL_MODELS/<adapter>/ if it was retrained there, else from the Hugging Face repo $ADAPTER_REPO (<adapter>/).
#   The server answers at $VLLMSERVER_BASE_URL (OpenAI-compatible).
# serve_hf <served-name> <hf-repo> [vLLM options...]   (vLLM only)
#   Serves a Hugging Face model as is (its own chat template), for models outside model_registry such as the
#   evasion attacker, under <served-name> at $VLLMSERVER_BASE_URL.
#
# Settings (environment):
#   MODELS_DIR        downloaded checkpoints (default models/; the Ollama store is models/ollama)
#   WORKERS           messages queried concurrently (default 8)
#   OLLAMA_BIN        Ollama binary (default: the one `bash setup.sh --ollama` installs, else `ollama` on PATH)
#   OLLAMA_PORT       port of the private Ollama server (default 11435)
#   VLLM_BIN          vLLM binary (default .venv-vllm/bin/vllm)
#   VLLM_SERVER_PORT  port of the vLLM server (default 8000)
#   GPU_MEM_UTIL      fraction of GPU memory vLLM may use (default 0.85)
#   ADAPTER_REPO      Hugging Face repo with the LoRA adapters (default ZhiqiEliWang/scambridge-ablation-adapters)
#   LOCAL_MODELS      retrained checkpoints (default models/retrained, where train_detector/train_detectors.sh
#                     exports them). A fine-tuned tag found there as <tag>/ (merged checkpoint + gguf/) is served
#                     instead of the Hugging Face release, so --mode rerun evaluates the retrained model; likewise a
#                     retrained LoRA adapter found there as <adapter>/adapter_model.safetensors.

MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
WORKERS="${WORKERS:-8}"
OLLAMA_PORT="${OLLAMA_PORT:-11435}"
VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
VLLM_BIN="${VLLM_BIN:-$ROOT/.venv-vllm/bin/vllm}"
if [[ -z ${OLLAMA_BIN:-} ]]; then
  OLLAMA_BIN="$ROOT/.tools/ollama/bin/ollama"
  [[ -x $OLLAMA_BIN ]] || OLLAMA_BIN=ollama
fi
HF="${HF:-$(dirname "$(command -v "$PYTHON")")/hf}"
LOCAL_MODELS="${LOCAL_MODELS:-$MODELS_DIR/retrained}"
ADAPTER_REPO="${ADAPTER_REPO:-ZhiqiEliWang/scambridge-ablation-adapters}"
export WORKERS OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT" VLLMSERVER_BASE_URL="http://127.0.0.1:$VLLM_SERVER_PORT/v1"

OLLAMA_PID=""
VLLM_PID=""

stop_servers() {
  [[ -n $VLLM_PID ]] && stop_model
  if [[ -n $OLLAMA_PID ]]; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    OLLAMA_PID=""
  fi
}
trap stop_servers EXIT

# ollama_up: start a private Ollama server on $GPU with its own model store (once per script)
ollama_up() {
  curl -sf "$OLLAMA_HOST/api/version" >/dev/null && return 0
  mkdir -p "$MODELS_DIR" "$OUT_DIR/logs"
  command -v "$OLLAMA_BIN" >/dev/null || die "Ollama not found; run: bash setup.sh --ollama"
  log "starting Ollama $("$OLLAMA_BIN" --version 2>/dev/null | grep -o '[0-9.]*$') on GPU $GPU (log: $OUT_DIR/logs/ollama.log)"
  CUDA_VISIBLE_DEVICES=$GPU OLLAMA_MODELS="$MODELS_DIR/ollama" OLLAMA_NUM_PARALLEL=$WORKERS \
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NOPRUNE=1 \
    nohup "$OLLAMA_BIN" serve >> "$OUT_DIR/logs/ollama.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 60); do
    curl -sf "$OLLAMA_HOST/api/version" >/dev/null && return 0
    kill -0 "$OLLAMA_PID" 2>/dev/null || break
    sleep 1
  done
  die "Ollama did not start; see $OUT_DIR/logs/ollama.log"
}

# ollama_model <tag>: make <tag> available in the private Ollama store
ollama_model() {
  local tag=$1
  eval "$("$PYTHON" -m llm_query.model_registry resolve "$tag")"
  local localdir="$LOCAL_MODELS/$M_NAME"
  if [[ $M_SOURCE == hf && -f $localdir/gguf/model.gguf ]]; then
    # (re-)register every time: the store may still hold the released model under the same name
    step "register the retrained $tag from $localdir" \
      bash -c "cd '$localdir/gguf' && '$OLLAMA_BIN' create '$M_NAME' -f Modelfile >> '$OUT_DIR/logs/ollama_pull.log' 2>&1"
    return 0
  fi
  "$OLLAMA_BIN" show "$tag" >/dev/null 2>&1 && return 0
  if [[ $M_SOURCE == ollama-library ]]; then
    [[ $tag == gemma3:1b-it-fp16 ]] && ! "$OLLAMA_BIN" pull "$tag" >> "$OUT_DIR/logs/ollama_pull.log" 2>&1 \
      && die "the Ollama registry no longer serves $tag to Ollama 0.17.6 (see README); use --backend vllm"
    step "pull $tag from the Ollama library" bash -c "'$OLLAMA_BIN' pull '$tag' >> '$OUT_DIR/logs/ollama_pull.log' 2>&1"
  else
    local dir="$MODELS_DIR/hf/$M_NAME"
    step "download $M_REPO (GGUF)" "$HF" download "$M_REPO" --include "gguf/*" --local-dir "$dir" --quiet
    # the released Modelfile is the one the paper used: same template, stop tokens and sampling defaults
    step "register $tag in Ollama" bash -c "cd '$dir/gguf' && '$OLLAMA_BIN' create '$M_NAME' -f Modelfile"
    rm -rf "$dir"  # Ollama keeps its own copy of the weights
  fi
}

# vllm_up <tag>: serve one model with vLLM on $GPU
vllm_up() {
  local tag=$1 target
  [[ -x $VLLM_BIN ]] || die "vLLM not found at $VLLM_BIN; run: bash setup.sh --vllm"
  mkdir -p "$MODELS_DIR" "$OUT_DIR/logs"
  eval "$("$PYTHON" -m llm_query.model_registry resolve "$tag")"
  target=$M_REPO
  if [[ $M_SOURCE == hf && -f $LOCAL_MODELS/$M_NAME/config.json ]]; then
    target="$LOCAL_MODELS/$M_NAME"
    log "using the retrained checkpoint $target"
  elif [[ $M_GGUF_ONLY == 1 ]]; then
    target="$MODELS_DIR/hf/$M_NAME/hf"
    if [[ ! -f $target/model.safetensors ]]; then
      "$HF" download "$M_REPO" gguf/model.gguf --local-dir "$MODELS_DIR/hf/$M_NAME" --quiet
      step "convert the GGUF-only $tag to a Hugging Face checkpoint" env CUDA_VISIBLE_DEVICES= \
        "$(dirname "$VLLM_BIN")/python" "$ROOT/llm_query/gguf_to_hf.py" "$MODELS_DIR/hf/$M_NAME/gguf" \
        "$M_BASE" "$target"
      rm -rf "$MODELS_DIR/hf/$M_NAME/gguf"
    fi
  fi
  export VLLMSERVER_INLINE_REASONING=$M_INLINE_REASONING
  vllm_launch "$M_NAME" "$target" "${M_VLLM_ARGS[@]}"
}

# vllm_launch <name> <model path or HF repo> [vLLM options...]: start vLLM on $GPU and wait until it answers
vllm_launch() {
  local name=$1 target=$2; shift 2
  local log="$OUT_DIR/logs/vllm_${name//[:\/]/_}.log"
  curl -sf "$VLLMSERVER_BASE_URL/models" >/dev/null \
    && die "a server already answers on port $VLLM_SERVER_PORT; stop it or set VLLM_SERVER_PORT"
  log "starting vLLM for $name ($target) on GPU $GPU (log: $log)"
  # PyTorch's top-k/top-p sampler instead of FlashInfer's, which compiles CUDA code on first use (needs a toolchain)
  CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 nohup "$VLLM_BIN" serve "$target" "$@" \
    --host 127.0.0.1 --port "$VLLM_SERVER_PORT" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$WORKERS" --generation-config auto > "$log" 2>&1 &
  VLLM_PID=$!
  for _ in $(seq 360); do
    curl -sf "$VLLMSERVER_BASE_URL/models" >/dev/null && { log "vLLM ready"; return 0; }
    kill -0 "$VLLM_PID" 2>/dev/null || break
    sleep 5
  done
  die "vLLM did not start for $name; see $log"
}

# lora_adapter <adapter>: set ADAPTER_DIR to a local copy of the adapter (retrained, or downloaded once)
lora_adapter() {
  local name=$1
  if [[ -f $LOCAL_MODELS/$name/adapter_model.safetensors ]]; then
    ADAPTER_DIR=$LOCAL_MODELS/$name
    log "using the retrained adapter $ADAPTER_DIR"
    return 0
  fi
  ADAPTER_DIR=$MODELS_DIR/adapters/$name
  [[ -f $ADAPTER_DIR/adapter_model.safetensors ]] && return 0
  step "download the LoRA adapter $name ($ADAPTER_REPO)" "$HF" download "$ADAPTER_REPO" \
    --include "$name/adapter_config.json" "$name/adapter_model.safetensors" --local-dir "$MODELS_DIR/adapters" --quiet
}

serve_lora() {
  local base=$1 name modules=(); shift
  [[ $BACKEND == vllm ]] || die "LoRA adapters are served with vLLM only; use --backend vllm"
  [[ -x $VLLM_BIN ]] || die "vLLM not found at $VLLM_BIN; run: bash setup.sh --vllm"
  for name in "$@"; do
    lora_adapter "$name"
    modules+=("$name=$ADAPTER_DIR")
  done
  eval "$("$PYTHON" -m llm_query.model_registry resolve "$base")"
  # the base model's own chat template, as the adapters were evaluated; the answer schema applies after </think>
  vllm_launch "${M_NAME}_lora" "$M_REPO" --served-model-name "$M_NAME" --reasoning-parser qwen3 \
    --max-model-len 8192 --enable-lora --max-lora-rank 16 --max-loras $# --lora-modules "${modules[@]}"
}

serve_hf() {
  local name=$1 repo=$2; shift 2
  [[ $BACKEND == vllm ]] || die "$repo is served with vLLM only; use --backend vllm"
  [[ -x $VLLM_BIN ]] || die "vLLM not found at $VLLM_BIN; run: bash setup.sh --vllm"
  vllm_launch "$name" "$repo" --served-model-name "$name" "$@"
}

serve_model() {
  local tag=$1
  if [[ $BACKEND == ollama ]]; then
    ollama_up
    ollama_model "$tag"
    LLM="ollama/$tag"
  else
    vllm_up "$tag"
    LLM="vllmserver/$tag"
  fi
  export LLM
}

stop_model() {
  [[ -z $VLLM_PID ]] && return 0
  kill "$VLLM_PID" 2>/dev/null || true
  while kill -0 "$VLLM_PID" 2>/dev/null; do sleep 1; done
  VLLM_PID=""
}

run_eval() {
  local config=$1 out=$2 regex=${3:-} runs run tag name
  out=$(realpath -m "$out")
  mapfile -t runs < <("$PYTHON" -m llm_query.model_registry make-config "$config" "$out" "$BACKEND" "$regex") \
    || die "could not prepare $config"
  (( ${#runs[@]} )) || { log "no models of $config to rerun"; return 0; }
  log "rerunning ${#runs[@]} model(s) of $config on $BACKEND into $out"
  for run in "${runs[@]}"; do
    IFS=$'\t' read -r tag name <<< "$run"
    [[ $tag != - ]] && serve_model "$tag"
    if [[ $BACKEND == vllm ]]; then
      step "evaluate $tag ($config)" "$PYTHON" -m eval_detector.performance \
        --config-path "$out" --config-name "$name" hydra.run.dir="$out/.hydra"
      stop_model
    fi
  done
  if [[ $BACKEND == ollama ]]; then
    step "evaluate ($config)" "$PYTHON" -m eval_detector.performance \
      --config-path "$out" --config-name run_config hydra.run.dir="$out/.hydra"
  fi
}
