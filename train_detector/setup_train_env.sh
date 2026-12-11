#!/usr/bin/env bash
# Training environment, only needed to retrain the detectors (train_detector/train_detectors.sh).
# Builds .venv-train (Python 3.12.12) with the exact package versions of the paper's training runs
# (requirements-train.txt, torch 2.9.1+cu130), LLaMA-Factory at commit 9fd4b09 with the paper's
# text-only Gemma3 patch (editable install, cloned into .venv-train/src/LLaMA-Factory), and llama.cpp
# at commit 03914c7ef (./llama.cpp) for the GGUF conversion. No GPU is needed to install it.
# Needs uv, git and internet. Runtime: download-bound, ~3.5 GB of wheels (33 s here with a warm uv cache).
# Disk: 5.7 GB env + a shallow llama.cpp clone, plus the wheels in the uv cache (set UV_CACHE_DIR to a
# large disk). Rerunning is safe.
source "$(dirname "${BASH_SOURCE[0]}")/../main_exp_scripts/lib/common.sh"

LF_COMMIT=9fd4b094d4adadd34bc46769d385d11870103ad7
LLAMACPP_COMMIT=03914c7ef826caf0b6371a6d1de270cda102b542
VENV=${TRAIN_VENV:-$ROOT/.venv-train}
LF_DIR=$VENV/src/LLaMA-Factory
LLAMACPP_DIR=$ROOT/llama.cpp
PATCH=$ROOT/train_detector/llamafactory-gemma3-text-only.patch

install_packages() {
  [[ -x $VENV/bin/python ]] || uv venv --python 3.12.12 "$VENV"
  uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match -r requirements-train.txt
}

# git fetch of a single commit keeps the clones small
fetch_commit() {
  local url=$1 dir=$2 commit=$3
  if [[ ! -d $dir/.git ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  fi
  if [[ $(git -C "$dir" rev-parse HEAD 2>/dev/null) != "$commit" ]]; then
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q "$commit"
  fi
}

install_llamafactory() {
  fetch_commit https://github.com/hiyouga/LLaMA-Factory.git "$LF_DIR" "$LF_COMMIT"
  git -C "$LF_DIR" apply --reverse --check "$PATCH" 2>/dev/null || git -C "$LF_DIR" apply "$PATCH"
  uv pip install --python "$VENV/bin/python" --no-deps -e "$LF_DIR"
}

install_llamacpp() {
  if [[ -d $LLAMACPP_DIR && ! -d $LLAMACPP_DIR/.git ]]; then
    die "$LLAMACPP_DIR exists but is not a git checkout; move it away"
  fi
  if [[ -d $LLAMACPP_DIR/.git && $(git -C "$LLAMACPP_DIR" rev-parse HEAD) != "$LLAMACPP_COMMIT" ]]; then
    die "$LLAMACPP_DIR is not at commit $LLAMACPP_COMMIT (the paper's GGUF converter); move it away"
  fi
  fetch_commit https://github.com/ggml-org/llama.cpp.git "$LLAMACPP_DIR" "$LLAMACPP_COMMIT"
}

check_env() {
  "$VENV/bin/llamafactory-cli" version
  "$VENV/bin/python" - <<'EOF'
import importlib.metadata as md, sys
pins = {"torch": "2.9.1+cu130", "transformers": "4.57.1", "peft": "0.17.1", "trl": "0.9.6",
        "accelerate": "1.11.0", "datasets": "4.0.0", "tokenizers": "0.22.1", "tyro": "0.8.14",
        "llamafactory": "0.9.4.dev0"}
bad = {k: md.version(k) for k, v in pins.items() if md.version(k) != v}
print(f"python {sys.version.split()[0]};", ", ".join(f"{k} {md.version(k)}" for k in pins))
sys.exit(f"version mismatch: {bad}" if bad or sys.version.split()[0] != "3.12.12" else 0)
EOF
  du -sh "$VENV" "$LLAMACPP_DIR"
}

step "install pinned packages into $VENV" install_packages
step "install LLaMA-Factory $LF_COMMIT + Gemma3 text-only patch" install_llamafactory
step "fetch llama.cpp $LLAMACPP_COMMIT" install_llamacpp
step "check the training environment" check_env
