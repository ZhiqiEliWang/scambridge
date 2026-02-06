#!/bin/bash
# Run all 6 non-LLM baseline experiments (3 SVM + 3 RoBERTa)
#
# Usage:
#   ./config/non_llm_baseline/run_all.sh              # Run all 6 experiments
#   ./config/non_llm_baseline/run_all.sh --svm-only   # Run only SVM (3 experiments)
#   ./config/non_llm_baseline/run_all.sh --roberta-only  # Run only RoBERTa (3 experiments)

set -e

# Get project root (two levels up from this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

# Output base directory
OUTPUT_BASE="results/non_llm_ood"

# All configs
SVM_CONFIGS=(
    "svm_romance_ephishllm_to_psyscam"
    "svm_psyscam_ephishllm_to_romance"
    "svm_psyscam_romance_to_ephishllm"
)

ROBERTA_CONFIGS=(
    "roberta_romance_ephishllm_to_psyscam"
    "roberta_psyscam_ephishllm_to_romance"
    "roberta_psyscam_romance_to_ephishllm"
)

# Parse arguments
RUN_SVM=true
RUN_ROBERTA=true

for arg in "$@"; do
    case $arg in
        --svm-only)
            RUN_ROBERTA=false
            ;;
        --roberta-only)
            RUN_SVM=false
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --svm-only      Run only SVM experiments"
            echo "  --roberta-only  Run only RoBERTa experiments"
            echo "  --help          Show this help message"
            exit 0
            ;;
    esac
done

# Track which experiments were run
COMPLETED_CONFIGS=()

echo "=============================================="
echo "Non-LLM Baseline Experiments"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo ""

# Run SVM experiments
if [ "$RUN_SVM" = true ]; then
    echo "### SVM Experiments ###"
    for config in "${SVM_CONFIGS[@]}"; do
        echo ""
        echo ">>> Running: $config"
        python eval_detector/non_llm_methods.py --config-name="$config"
        COMPLETED_CONFIGS+=("$config")
    done
fi

# Run RoBERTa experiments
if [ "$RUN_ROBERTA" = true ]; then
    echo ""
    echo "### RoBERTa Experiments ###"
    for config in "${ROBERTA_CONFIGS[@]}"; do
        echo ""
        echo ">>> Running: $config"
        python eval_detector/non_llm_methods.py --config-name="$config"
        COMPLETED_CONFIGS+=("$config")
    done
fi

echo ""
echo "=============================================="
echo "All experiments complete!"
echo "=============================================="

# Print summary table with metrics
echo ""
echo "=============================================="
echo "RESULTS SUMMARY"
echo "=============================================="
echo ""
printf "%-45s %10s %10s %10s %10s\n" "Experiment" "Accuracy" "Precision" "Recall" "F1"
printf "%-45s %10s %10s %10s %10s\n" "---------------------------------------------" "----------" "----------" "----------" "----------"

for config in "${COMPLETED_CONFIGS[@]}"; do
    metrics_file="${OUTPUT_BASE}/${config}/metrics.json"
    if [ -f "$metrics_file" ]; then
        # Extract metrics using python for reliable JSON parsing
        metrics=$(python -c "
import json
with open('$metrics_file') as f:
    m = json.load(f)
print(f\"{m['accuracy']:.4f} {m['precision']:.4f} {m['recall']:.4f} {m['f1']:.4f}\")
")
        read -r acc prec rec f1 <<< "$metrics"
        printf "%-45s %10s %10s %10s %10s\n" "$config" "$acc" "$prec" "$rec" "$f1"
    else
        printf "%-45s %10s %10s %10s %10s\n" "$config" "N/A" "N/A" "N/A" "N/A"
    fi
done

echo ""
echo "=============================================="
