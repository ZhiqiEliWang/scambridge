#!/usr/bin/env bash

set -euo pipefail

ENV_NAME="scam"
METRICS_ENV_NAME="explainer_metrics"
METRICS_ENV_FILE="environment.explainer_metrics.yml"
RECREATE_ENV=0
SKIP_LLAMA_CPP=0
SKIP_METRICS_ENV=0
NON_INTERACTIVE=0

usage() {
    cat <<'EOF'
Usage: bash setup.sh [options]

Options:
  --env-name <name>          Main conda environment name (default: scam)
  --metrics-env-name <name>  Metrics conda environment name (default: explainer_metrics)
  --recreate-env             Remove and recreate conda environments
  --skip-llama-cpp           Skip cloning llama.cpp
  --skip-metrics-env         Skip creating metrics environment
  --yes, -y                  Non-interactive mode (keep existing env unless --recreate-env)
  --help, -h                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --env-name requires a value"
                exit 1
            fi
            ENV_NAME="$2"
            shift 2
            ;;
        --metrics-env-name)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --metrics-env-name requires a value"
                exit 1
            fi
            METRICS_ENV_NAME="$2"
            shift 2
            ;;
        --recreate-env)
            RECREATE_ENV=1
            shift
            ;;
        --skip-llama-cpp)
            SKIP_LLAMA_CPP=1
            shift
            ;;
        --skip-metrics-env)
            SKIP_METRICS_ENV=1
            shift
            ;;
        --yes|-y)
            NON_INTERACTIVE=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

echo "================================================"
echo "  ScamBridge Project Setup Script"
echo "================================================"
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f "environment.yml" ]]; then
    echo "ERROR: environment.yml not found in $SCRIPT_DIR"
    exit 1
fi

if [[ "$SKIP_METRICS_ENV" -eq 0 && ! -f "$METRICS_ENV_FILE" ]]; then
    echo "ERROR: $METRICS_ENV_FILE not found in $SCRIPT_DIR"
    exit 1
fi

env_exists() {
    local env_name="$1"
    conda info --envs | awk 'NR>2 {gsub("\\*", "", $1); print $1}' | grep -Fxq "$env_name"
}

setup_conda_env() {
    local env_name="$1"
    local env_file="$2"

    ENV_EXISTS=0
    if env_exists "$env_name"; then
        ENV_EXISTS=1
    fi

    if [[ "$ENV_EXISTS" -eq 1 ]]; then
        if [[ "$RECREATE_ENV" -eq 1 ]]; then
            echo "Removing existing environment '$env_name'..."
            conda env remove -n "$env_name" -y
            echo "Creating environment '$env_name' from $env_file..."
            conda env create -n "$env_name" -f "$env_file"
            echo "Environment recreated successfully."
        elif [[ "$NON_INTERACTIVE" -eq 1 ]]; then
            echo "Environment '$env_name' already exists; keeping it."
        else
            read -r -p "Environment '$env_name' exists. Recreate it? (y/N): " REPLY
            if [[ "$REPLY" =~ ^[Yy]$ ]]; then
                echo "Removing existing environment '$env_name'..."
                conda env remove -n "$env_name" -y
                echo "Creating environment '$env_name' from $env_file..."
                conda env create -n "$env_name" -f "$env_file"
                echo "Environment recreated successfully."
            else
                echo "Keeping existing environment '$env_name'."
            fi
        fi
    else
        echo "Creating environment '$env_name' from $env_file..."
        conda env create -n "$env_name" -f "$env_file"
        echo "Environment created successfully."
    fi
}

echo "[1/4] Checking for conda installation..."
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda is not installed or not in PATH."
    echo "Install Miniconda/Anaconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
echo "Conda found: $(conda --version)"

CONDA_BASE="$(conda info --base)"
if [[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
    # Enables `conda activate`/`conda` subcommands in non-interactive shells.
    # shellcheck disable=SC1090
    source "$CONDA_BASE/etc/profile.d/conda.sh"
fi
echo ""

echo "[2/4] Setting up llama.cpp..."
if [[ "$SKIP_LLAMA_CPP" -eq 1 ]]; then
    echo "Skipping llama.cpp clone (--skip-llama-cpp)."
elif [[ -d "llama.cpp/.git" ]]; then
    echo "llama.cpp already exists, skipping clone."
else
    echo "Cloning llama.cpp repository..."
    git clone https://github.com/ggml-org/llama.cpp.git
    echo "llama.cpp cloned successfully."
fi
echo ""

echo "[3/4] Setting up conda environment ($ENV_NAME)..."
setup_conda_env "$ENV_NAME" "environment.yml"
echo ""

if [[ "$SKIP_METRICS_ENV" -eq 1 ]]; then
    echo "[4/4] Skipping metrics conda environment (--skip-metrics-env)."
else
    echo "[4/4] Setting up metrics conda environment ($METRICS_ENV_NAME)..."
    setup_conda_env "$METRICS_ENV_NAME" "$METRICS_ENV_FILE"
fi
echo ""

echo "================================================"
echo "  Setup Complete"
echo "================================================"
echo "Activate the main environment with:"
echo "  conda activate $ENV_NAME"
if [[ "$SKIP_METRICS_ENV" -eq 0 ]]; then
    echo "Activate the metrics environment with:"
    echo "  conda activate $METRICS_ENV_NAME"
fi
echo ""
echo "Next steps:"
echo "  1. Install LLaMA-Factory if you plan to fine-tune."
echo "  2. Build llama.cpp if local inference requires it."
echo "  3. Run scripts from README usage examples."
