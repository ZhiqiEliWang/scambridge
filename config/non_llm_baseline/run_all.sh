#!/bin/bash
# Run all 6 non-LLM baseline experiments (3 SVM + 3 RoBERTa)
#
# Usage:
#   ./config/non_llm_baseline/run_all.sh              # Run all 6 experiments
#   ./config/non_llm_baseline/run_all.sh --svm-only   # Run only SVM (3 experiments)
#   ./config/non_llm_baseline/run_all.sh --roberta-only  # Run only RoBERTa (3 experiments)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

OUTPUT_BASE="results/non_llm_ood"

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

COMPLETED_CONFIGS=()

echo "=============================================="
echo "Non-LLM Baseline Experiments"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo ""

if [ "$RUN_SVM" = true ]; then
    echo "### SVM Experiments ###"
    for config in "${SVM_CONFIGS[@]}"; do
        echo ""
        echo ">>> Running: $config"
        python -m eval_detector.non_llm_methods --config-name="$config"
        COMPLETED_CONFIGS+=("$config")
    done
fi

if [ "$RUN_ROBERTA" = true ]; then
    echo ""
    echo "### RoBERTa Experiments ###"
    for config in "${ROBERTA_CONFIGS[@]}"; do
        echo ""
        echo ">>> Running: $config"
        python -m eval_detector.non_llm_methods --config-name="$config"
        COMPLETED_CONFIGS+=("$config")
    done
fi

echo ""
echo "=============================================="
echo "All experiments complete!"
echo "=============================================="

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
