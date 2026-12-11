#!/usr/bin/env bash
# Set up the environments. Run from anywhere; everything is installed inside the repository.
#
#   bash setup.sh                      .venv (Python 3.11, requirements.txt): data, evaluation, analyses, user study
#                                      ~2 min, ~1.5 GB
#   bash setup.sh --ollama             + Ollama 0.17.6, the version the paper used, in .tools/ollama. ~1 min, ~4 GB
#   bash setup.sh --vllm               + vLLM 0.28.0 in .venv-vllm. ~5 min, ~8 GB
#   bash setup.sh --baselines          + torch and transformers in .venv (SVM/RoBERTa baselines, explainer).
#                                      ~3 min, ~6 GB
#   bash setup.sh --train              + .venv-train for fine-tuning: the paper's package versions, LLaMA-Factory and
#                                      llama.cpp at the paper's commits (train_detector/setup_train_env.sh). ~5 min, ~6 GB
#   bash setup.sh --explainer-metrics  + conda env explainer_metrics (environment.explainer_metrics.yml), only for
#                                      eval_explainer/run_metrics.py, whose dependencies conflict with .venv
#
# Options combine. Running the models (--mode rerun) needs --ollama or --vllm and an NVIDIA GPU.
# Requires uv (https://docs.astral.sh/uv/); installs it into ~/.local/bin if missing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OLLAMA_VERSION=0.17.6
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }

for arg in "$@"; do
  case $arg in
    --ollama | --vllm | --baselines | --train | --explainer-metrics) ;;
    -h | --help) sed -n '2,/^[^#]/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) log "unknown option $arg (see --help)"; exit 1 ;;
  esac
done

if ! command -v uv >/dev/null; then
  log "installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

log "creating .venv from requirements.txt"
uv venv --quiet --allow-existing --python 3.11 .venv
uv pip install --quiet --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import pandas, statsmodels, sklearn, ollama, openai; print('.venv OK')"

for arg in "$@"; do
  case $arg in
    --ollama)
      log "installing Ollama $OLLAMA_VERSION into .tools/ollama"
      command -v zstd >/dev/null || { log "zstd is required to unpack Ollama (e.g. apt install zstd)"; exit 1; }
      mkdir -p .tools/ollama
      curl -fL --progress-bar "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-linux-amd64.tar.zst" \
        | tar --zstd -x -C .tools/ollama
      .tools/ollama/bin/ollama --version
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
      command -v conda >/dev/null || { log "conda is required for --explainer-metrics"; exit 1; }
      log "creating the conda env explainer_metrics"
      conda env create -n explainer_metrics -f environment.explainer_metrics.yml
      ;;
  esac
done
log "done; activate with: source .venv/bin/activate"
