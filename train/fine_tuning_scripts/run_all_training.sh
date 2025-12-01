#!/bin/bash

# Script to run all fine-tuning training scripts sequentially
# This will train all model variants one after another

set -e  # Exit on any error

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
LOG_DIR="${SCRIPT_DIR}/logs"

# Create logs directory if it doesn't exist
mkdir -p "${LOG_DIR}"

# Get current timestamp for log file naming
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "=========================================="
echo "Starting sequential training runs"
echo "Timestamp: ${TIMESTAMP}"
echo "Logs will be saved to: ${LOG_DIR}"
echo "=========================================="
echo ""

# Array of training scripts to run
SCRIPTS=(
    # "psyscam_oss120b_to_qwen3_0.6b_minimal_system_prompt.sh"
    "psyscam_oss120b_to_qwen3_0.6b_full_system_prompt.sh"
    "psyscam_oss120b_to_qwen3_0.6b_full_system_prompt_larger_adapter.sh"
    "psyscam_oss120b_to_qwen3_0.6b_full_system_prompt_even_larger_adapter.sh"
    "psyscam_oss120b_to_qwen3_1.7b_full_system_prompt_larger_adapter.sh"
    "psyscam_oss120b_to_qwen3_8b_full_system_prompt_larger_adapter.sh"
)

# Track successful and failed runs
SUCCESSFUL_RUNS=()
FAILED_RUNS=()

# Run each script sequentially
for script in "${SCRIPTS[@]}"; do
    SCRIPT_PATH="${SCRIPT_DIR}/${script}"
    LOG_FILE="${LOG_DIR}/${script%.sh}_${TIMESTAMP}.log"
    
    echo "=========================================="
    echo "Running: ${script}"
    echo "Started at: $(date)"
    echo "Log file: ${LOG_FILE}"
    echo "=========================================="
    
    # Run the script and capture output
    if bash "${SCRIPT_PATH}" 2>&1 | tee "${LOG_FILE}"; then
        echo ""
        echo "✓ Successfully completed: ${script}"
        echo "Finished at: $(date)"
        SUCCESSFUL_RUNS+=("${script}")
    else
        echo ""
        echo "✗ Failed: ${script}"
        echo "Failed at: $(date)"
        FAILED_RUNS+=("${script}")
        
        # Ask if we should continue or stop
        echo ""
        echo "Training script failed. Check log: ${LOG_FILE}"
        echo "Do you want to continue with remaining scripts? (y/n)"
        read -r response
        if [[ ! "$response" =~ ^[Yy]$ ]]; then
            echo "Stopping training sequence."
            break
        fi
    fi
    
    echo ""
    echo "Waiting 10 seconds before next run..."
    sleep 10
    echo ""
done

# Print summary
echo ""
echo "=========================================="
echo "Training Sequence Complete"
echo "Finished at: $(date)"
echo "=========================================="
echo ""
echo "Summary:"
echo "--------"
echo "Successful runs: ${#SUCCESSFUL_RUNS[@]}"
for script in "${SUCCESSFUL_RUNS[@]}"; do
    echo "  ✓ ${script}"
done
echo ""
echo "Failed runs: ${#FAILED_RUNS[@]}"
for script in "${FAILED_RUNS[@]}"; do
    echo "  ✗ ${script}"
done
echo ""
echo "All logs saved to: ${LOG_DIR}"
echo "=========================================="

