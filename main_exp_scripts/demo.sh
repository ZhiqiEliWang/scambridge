#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
source "$ROOT/main_exp_scripts/lib/serve.sh"

usage() {
  echo 'Usage: bash main_exp_scripts/demo.sh --message "Text to classify" [--gpu N]'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ ${1:-} != --message || -z ${2:-} || ! $2 =~ [^[:space:]] ]]; then
  usage >&2
  exit 2
fi
message=$2
shift 2
if (( $# )) && [[ $# != 2 || $1 != --gpu || ! $2 =~ ^[0-9]+$ ]]; then
  usage >&2
  exit 2
fi

GPU=${2:-}
BACKEND=ollama
export WORKERS=1
mkdir -p "$OUT_DIR/logs"
command -v "$PYTHON" >/dev/null || die "Run bash setup.sh --ollama first."
serve_model qwen3_0.6b_psyscam:latest
detector=$LLM
serve_model qwen3_0.6b_explainer:latest
printf '%s' "$message" | "$PYTHON" -m eval_explainer.demo "$detector" "$LLM"
