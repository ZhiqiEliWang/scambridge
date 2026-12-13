# Shared options, logging and input checks for reproduction scripts.
# Source this file, then call parse_args "$@".

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/main_exp_scripts/lib/threads.sh"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-}"
MODE="${MODE:-saved}"
BACKEND="${BACKEND:-ollama}"
GPU="${GPU:-0}"
LIMIT="${LIMIT:-}"
SCRIPT_NAME="$(basename "${0}" .sh)"
T0=$(date +%s)
LOG_FILE=""
CURRENT_STEP=""
FAILURE_LINE=""

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

elapsed() {
  local s=$(( $(date +%s) - T0 ))
  printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60))
}

finish_script() {
  local rc=$?
  trap - EXIT
  if declare -F stop_servers >/dev/null; then stop_servers || true; fi
  [[ -n $LOG_FILE ]] || return "$rc"
  if (( rc == 0 )); then
    log "COMPLETED: $SCRIPT_NAME ($(elapsed))"
    if [[ -d $OUT_DIR/$SCRIPT_NAME ]]; then
      log "Results: $OUT_DIR/$SCRIPT_NAME/"
    fi
    [[ -z $LIMIT || $MODE != rerun ]] || log "Limited run: --limit $LIMIT; see the sample counts above."
  else
    log "FAILED: $SCRIPT_NAME (exit $rc${FAILURE_LINE:+, line $FAILURE_LINE})"
    [[ -z $CURRENT_STEP ]] || log "Failed step: $CURRENT_STEP"
    log "Read the error above and the log below, then rerun the same command after fixing it."
  fi
  log "Log: $LOG_FILE"
  return "$rc"
}
trap finish_script EXIT
trap 'FAILURE_LINE=$LINENO' ERR

# step <description> <command...>: run a command with a start line and its wall time
step() {
  local desc=$1; shift
  local t0=$(date +%s)
  local previous_step=$CURRENT_STEP
  CURRENT_STEP=$desc
  log ">>> $desc"
  "$@"
  log "<<< $desc done in $(( $(date +%s) - t0 ))s (script total $(elapsed))"
  CURRENT_STEP=$previous_step
}

usage() {
  cat >&2 <<EOF
Usage: $0 [--no-romance | --with-romance] [--mode saved|rerun] [--backend ollama|vllm] [--gpu N] [--limit N] [--out DIR]

  --no-romance    (default) use only public inputs
  --with-romance  include Romance after applying the gated patch
  --mode saved    (default) recompute the result from the paper's saved model outputs; CPU only
  --mode rerun    regenerate the model outputs from the released checkpoints, then recompute
  --backend B     inference server for rerun mode: ollama (default, as in the paper) or vllm
  --gpu N         GPU index for the inference server (default 0)
  --limit N       rerun only the first N test messages per model (quick functionality check)
  --out DIR       output directory (default outputs/ or outputs/with-romance/)
EOF
}

# parse_args "$@": parse the common options; unknown options are left in EXTRA_ARGS
parse_args() {
  EXTRA_ARGS=()
  local selection=""
  while [[ $# -gt 0 ]]; do
    case $1 in
      --with-romance|--no-romance|--without-romance)
        local choice=0
        [[ $1 != --with-romance ]] || choice=1
        [[ -z $selection || $selection == "$choice" ]] || die "Choose either --no-romance or --with-romance."
        selection=$choice
        shift ;;
      --mode|--backend|--gpu|--limit|--out)
        [[ $# -ge 2 && $2 != --* ]] || die "$1 requires a value"
        [[ -n $2 || $1 == --gpu ]] || die "$1 requires a nonempty value"
        case $1 in
          --mode) MODE=$2 ;;
          --backend) BACKEND=$2 ;;
          --gpu) GPU=$2 ;;
          --limit) LIMIT=$2 ;;
          --out) OUT_DIR=$2 ;;
        esac
        shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) EXTRA_ARGS+=("$1"); shift ;;
    esac
  done
  [[ $MODE == saved || $MODE == rerun ]] || die "--mode must be saved or rerun, got '$MODE'"
  [[ $BACKEND == ollama || $BACKEND == vllm ]] || die "--backend must be ollama or vllm, got '$BACKEND'"
  [[ -z $LIMIT || $LIMIT =~ ^[1-9][0-9]*$ ]] || die "--limit must be a positive integer"
  [[ -z $GPU || $GPU =~ ^[0-9]+$ ]] || die "--gpu must be a GPU index (or empty for CPU)"
  command -v "$PYTHON" >/dev/null || die "Python env not found at $PYTHON; run: bash setup.sh"
  export SCAMBRIDGE_WITH_ROMANCE=${selection:-0}
  DATA_FLAG=--no-romance
  if (( SCAMBRIDGE_WITH_ROMANCE )); then
    DATA_FLAG=--with-romance
    OUT_DIR=${OUT_DIR:-$ROOT/outputs/with-romance}
  fi
  OUT_DIR=$(realpath -m "${OUT_DIR:-$ROOT/outputs}")
  mkdir -p "$OUT_DIR/logs"
  LOG_FILE="$OUT_DIR/logs/$SCRIPT_NAME.log"
  export MODE BACKEND GPU LIMIT OUT_DIR
  # keep a copy of everything the script prints
  if [[ ${REPRO_CAPTURED:-0} != 1 ]]; then
    exec > >(tee "$LOG_FILE") 2>&1
  fi
  log "$SCRIPT_NAME: mode=$MODE data=$DATA_FLAG backend=$BACKEND gpu=$GPU limit=${LIMIT:-all} out=$OUT_DIR"
  if [[ ${REPRO_CAPTURED:-0} != 1 ]]; then
    if (( SCAMBRIDGE_WITH_ROMANCE )) || [[ $SCRIPT_NAME == all_results || $SCRIPT_NAME == fig2_pt_distribution || $SCRIPT_NAME == table9_deployability ]]; then
      bash data/download_training_data.sh "$DATA_FLAG"
    fi
  fi
  unset REPRO_CAPTURED
}

# require <path...>: fail if an input is missing
require() {
  local p missing=0 training=0 packaged=0
  for p in "$@"; do
    if [[ ! -e $p ]]; then
      log "missing input: $p"
      missing=1
      if [[ $p == data/fine_tuning_data/* || $p == "$ROOT"/data/fine_tuning_data/* ]]; then
        training=1
      else
        packaged=1
      fi
    fi
  done
  (( missing == 0 )) && return 0
  (( training == 0 )) || log "Restore training inputs with: bash data/download_training_data.sh"
  (( packaged == 0 )) || log "Required repository files are missing; restore them from a complete checkout."
  die "required inputs are missing"
}
