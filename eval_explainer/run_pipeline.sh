#!/bin/bash

OUTPUT_DIR="results/evals/explainer_eval_test"
DEVICE="cuda"

echo "Starting Generation Phase..."

cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/python -m eval_explainer.run_generation \
    --output_dir "$OUTPUT_DIR" \
    --explainer_model "ollama/qwen3_0.6b_explainer:latest"

if [ $? -ne 0 ]; then
    echo "Generation failed."
    exit 1
fi

echo "Starting Evaluation Phase..."

eval "$(conda shell.bash hook)"
conda activate explainer_metrics

python -m eval_explainer.run_metrics \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --eval_baselines 

echo "Pipeline Finished!"