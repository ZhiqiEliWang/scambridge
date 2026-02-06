#!/bin/bash

# Configuration
OUTPUT_DIR="results/evals/explainer_eval_test"
DEVICE="cuda"

# ==========================================
# Phase 1: Generation
# ==========================================
echo "Starting Generation Phase..."

# Initialize conda for shell interaction
eval "$(conda shell.bash hook)"
conda activate scam 

python -m eval_explainer.run_generation \
    --output_dir "$OUTPUT_DIR" \
    --explainer_model "ollama/qwen3_0.6b_explainer:latest"

if [ $? -ne 0 ]; then
    echo "Generation failed."
    exit 1
fi

# ==========================================
# Phase 2: Evaluation
# ==========================================
echo "Starting Evaluation Phase..."

conda activate explainer_metrics 

python -m eval_explainer.run_metrics \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --eval_baselines 

echo "Pipeline Finished!"