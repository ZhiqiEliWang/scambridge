#!/usr/bin/env bash
# Set up the evaluation and training environments. Run from anywhere.
#
#   bash setup.sh                      .venv (Python 3.11, requirements.txt): data, evaluation, analyses, user study
#                                      ~2 min, ~1.5 GB
#   bash setup.sh --ollama             + Ollama 0.17.6, the version the paper used, in .tools/ollama. ~1 min, ~4 GB
#   bash setup.sh --vllm               + vLLM 0.28.0 in .venv-vllm. ~5 min, ~8 GB
#   bash setup.sh --baselines          + torch and transformers in .venv (SVM/RoBERTa baselines, explainer).
#                                      ~3 min, ~6 GB
#   bash setup.sh --train              + .venv-train for fine-tuning: the paper's package versions, LLaMA-Factory and
#                                      llama.cpp at the paper's commits (train_detector/setup_train_env.sh). ~5 min, ~6 GB
#   bash setup.sh --explainer-metrics  + .venv-explainer-metrics (Python 3.11), isolated from evaluation dependencies
#
# Options combine. The Ollama demo and smoke test also run on CPU.
# Requires uv (https://docs.astral.sh/uv/); installs it into ~/.local/bin if missing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source main_exp_scripts/lib/threads.sh
export PATH="$HOME/.local/bin:$PATH"
OLLAMA_VERSION=0.17.6
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }

for arg in "$@"; do
  case $arg in
    --ollama | --vllm | --baselines | --train | --explainer-metrics) ;;
    -h | --help) sed -n '2,/^[^#]/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) log "unknown option $arg (see --help)"; exit 1 ;;
  esac
done

mkdir -p outputs/logs
SETUP_LOG="$PWD/outputs/logs/setup.log"
SETUP_PHASE="verify packaged inputs"
exec > >(tee "$SETUP_LOG") 2>&1
finish_setup() {
  local rc=$?
  if (( rc != 0 )); then
    log "FAILED: setup during '$SETUP_PHASE' (exit $rc)"
    log "Read the error above, fix it, then rerun the same setup command."
  fi
  log "Log: $SETUP_LOG"
  return "$rc"
}
trap finish_setup EXIT
if ! sha256sum --quiet -c reproduction_inputs.sha256; then
  log "ERROR: packaged inputs are missing or modified; restore the listed files from a complete checkout."
  exit 1
fi

if ! command -v uv >/dev/null; then
  SETUP_PHASE="install uv"
  log "installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

SETUP_PHASE="install evaluation environment"
log "creating .venv from requirements.txt"
uv venv --quiet --allow-existing --python 3.11 .venv
uv pip install --quiet --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import pandas, statsmodels, sklearn, ollama, openai; print('.venv OK')"

for arg in "$@"; do
  SETUP_PHASE="install $arg"
  case $arg in
    --ollama)
      log "installing Ollama $OLLAMA_VERSION into .tools/ollama"
      if command -v zstd >/dev/null; then
        decompress=(zstd -dc)
      else
        log "using Python zstandard to unpack Ollama"
        uv pip install --quiet --python .venv/bin/python zstandard==0.23.0
        decompress=(.venv/bin/python -c 'import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)')
      fi
      mkdir -p .tools/ollama
      curl -fL --progress-bar "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-linux-amd64.tar.zst" \
        | "${decompress[@]}" | tar -x -C .tools/ollama
      .tools/ollama/bin/ollama --help > /dev/null
      log "Installed Ollama $OLLAMA_VERSION. The demo starts the local server."
      ;;
    --vllm)
      log "creating .venv-vllm from requirements-vllm.txt"
      uv venv --quiet --allow-existing --python 3.11 .venv-vllm
      uv pip install --quiet --python .venv-vllm/bin/python -r requirements-vllm.txt
      .venv-vllm/bin/vllm --version
      ;;
    --baselines)
      log "adding requirements-baselines.txt to .venv"
      uv pip install --quiet --python .venv/bin/python -r requirements.txt -r requirements-baselines.txt
      ;;
    --train)
      bash train_detector/setup_train_env.sh
      ;;
    --explainer-metrics)
      log "creating .venv-explainer-metrics from requirements-explainer-metrics.txt"
      uv venv --quiet --allow-existing --python 3.11 .venv-explainer-metrics
      uv pip install --quiet --python .venv-explainer-metrics/bin/python -r requirements-explainer-metrics.txt
      uv pip install --quiet --no-deps --python .venv-explainer-metrics/bin/python \
        'alignscore @ git+https://github.com/yuh-zha/AlignScore.git@a0936d5afee642a46b22f6c02a163478447aa493'
      .venv-explainer-metrics/bin/python -c 'from eval_explainer.metric_compat import load_alignscore; load_alignscore(); import bert_score, spacy; spacy.load("en_core_web_sm"); print("metrics env OK")'
      ;;
  esac
done
log "COMPLETED: setup"
log "Activate with: source .venv/bin/activate"
log "Run bash main_exp_scripts/all_results.sh --no-romance for public results, or use --with-romance after applying the gated patch."
