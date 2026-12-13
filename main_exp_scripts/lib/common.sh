# Shared helpers for the scripts in main_exp_scripts/. Source it; do not run it.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
#   parse_args "$@"
#
# The scripts that reproduce a table or figure share these options (see usage). After parse_args:
#   MODE     saved | rerun   saved: recompute the result from the paper's saved model outputs
#                            rerun: regenerate the model outputs first, then recompute
#   BACKEND  ollama | vllm   inference server used in rerun mode
#   GPU      GPU index for the inference server (rerun mode)
#   LIMIT    evaluate only the first N test messages per model (smoke test); empty = all
#   OUT_DIR  where results, figures and logs are written (default: outputs/)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs}"
MODE="${MODE:-saved}"
BACKEND="${BACKEND:-ollama}"
GPU="${GPU:-0}"
LIMIT="${LIMIT:-}"
SCRIPT_NAME="$(basename "${0}" .sh)"
T0=$(date +%s)

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

elapsed() {
  local s=$(( $(date +%s) - T0 ))
  printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
}

# step <description> <command...>: run a command with a start line and its wall time
step() {
  local desc=$1; shift
  local t0=$(date +%s)
  log ">>> $desc"
  "$@" || { local rc=$?; die "$desc failed (exit $rc); see the output above and $OUT_DIR/logs/"; }
  log "<<< $desc done in $(( $(date +%s) - t0 ))s (script total $(elapsed))"
}

usage() {
  cat >&2 <<EOF
Usage: $0 [--mode saved|rerun] [--backend ollama|vllm] [--gpu N] [--limit N] [--out DIR]

  --mode saved    (default) recompute the result from the paper's saved model outputs; CPU only
  --mode rerun    regenerate the model outputs from the released checkpoints, then recompute
  --backend B     inference server for rerun mode: ollama (default, as in the paper) or vllm
  --gpu N         GPU index for the inference server (default 0)
  --limit N       rerun only the first N test messages per model (quick functionality check)
  --out DIR       output directory (default outputs/)
EOF
}

# parse_args "$@": parse the common options; unknown options are left in EXTRA_ARGS
parse_args() {
  EXTRA_ARGS=()
  while [[ $# -gt 0 ]]; do
    case $1 in
      --mode) MODE=$2; shift 2 ;;
      --backend) BACKEND=$2; shift 2 ;;
      --gpu) GPU=$2; shift 2 ;;
      --limit) LIMIT=$2; shift 2 ;;
      --out) OUT_DIR=$2; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) EXTRA_ARGS+=("$1"); shift ;;
    esac
  done
  [[ $MODE == saved || $MODE == rerun ]] || die "--mode must be saved or rerun, got '$MODE'"
  [[ $BACKEND == ollama || $BACKEND == vllm ]] || die "--backend must be ollama or vllm, got '$BACKEND'"
  command -v "$PYTHON" >/dev/null || die "Python env not found at $PYTHON; run: bash setup.sh"
  mkdir -p "$OUT_DIR/logs"
  export MODE BACKEND GPU LIMIT OUT_DIR
  # keep a copy of everything the script prints
  exec > >(tee -a "$OUT_DIR/logs/$SCRIPT_NAME.log") 2>&1
  log "$SCRIPT_NAME: mode=$MODE backend=$BACKEND gpu=$GPU limit=${LIMIT:-all} out=$OUT_DIR"
}

# require <path...>: fail if an input is missing
require() {
  local p missing=0
  for p in "$@"; do
    if [[ ! -e $p ]]; then log "missing input: $p"; missing=1; fi
  done
  (( missing == 0 )) || die "inputs missing (the training data come from: bash data/download_training_data.sh)"
}
