#STEP 4: SFT - Leave-One-Out (train on pairs, leaving one dataset out)

DATASETS=("vanilla_v1_mixture_psyscam" "vanilla_v1_mixture_romance" "vanilla_v1_mixture_ephishllm")

# Function to check if model exists in ollama
model_exists() {
    ollama list | grep -q "^$1:"
}

# Function to get model name from datasets and model prefix
get_model_name() {
    local prefix="$1"
    local datasets="$2"
    local suffix=$(echo "$datasets" | sed 's/v1_mixture_//g' | sed 's/,/_/g')
    echo "${prefix}_${suffix}"
}
# Generate all pairs (combinations of 2)
for i in "${!DATASETS[@]}"; do
    for j in "${!DATASETS[@]}"; do
        if [ "$i" -lt "$j" ]; then
            PAIR="${DATASETS[$i]},${DATASETS[$j]}"
            echo "Training on: $PAIR"
            
            # Check and run ds_r1_1.5b
            MODEL_NAME=$(get_model_name "ds_r1_1.5b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train/fine_tuning_scripts/vanilla_sft_v1_mixture/ds_r1_1.5b.sh "$PAIR"
            fi
            
            # Check and run qwen3_0.6b
            MODEL_NAME=$(get_model_name "qwen3_0.6b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_0.6b.sh "$PAIR"
            fi
            
            # Check and run qwen3_1.7b
            MODEL_NAME=$(get_model_name "qwen3_1.7b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_1.7b.sh "$PAIR"
            fi
        fi
    done
done