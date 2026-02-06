#STEP 1: prepare the dataset (traing for distillation mixture and test for eval)
python -m data.utils.load_and_save_romance
python -m data.utils.load_and_save_ephishllm
python -m data.utils.load_and_save_psyscam_hybrid

#STEP 2: teacher inference
python -m train_detector.teacher_inference --input_file "data/eval_datasets/psyscam_hybrid_1458/train_detector.jsonl" --output_file "temp/psyscam_teacher_output.jsonl" --model "ollama/gpt-oss:120b" --generation_schema "scam_classification_reasoning" --cache_system_prompt --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/psyscam" --ds_name "v1_mixture_psyscam" --filter_correct_only

python -m train_detector.teacher_inference --input_file "data/eval_datasets/ephishllm_english_1000/train_detector.jsonl" --output_file "temp/ephishllm_teacher_output.jsonl" --model "ollama/gpt-oss:120b" --generation_schema "scam_classification_reasoning" --cache_system_prompt --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/ephishllm" --ds_name "v1_mixture_ephishllm" --filter_correct_only

python -m train_detector.teacher_inference --input_file "data/eval_datasets/romance_scams_1000/train_detector.jsonl" --output_file "temp/romance_teacher_output.jsonl" --model "ollama/gpt-oss:120b" --generation_schema "scam_classification_reasoning" --cache_system_prompt --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/romance" --ds_name "v1_mixture_romance" --filter_correct_only

#STEP 3: Manually update the dataset_info.json to place all three files

#STEP 4: SFT - Leave-One-Out (train on pairs, leaving one dataset out)

DATASETS=("v1_mixture_psyscam" "v1_mixture_romance" "v1_mixture_ephishllm")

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
                bash train_detector/fine_tuning_scripts/loo/ds_r1_1.5b.sh "$PAIR"
            fi
            
            # Check and run qwen3_0.6b
            MODEL_NAME=$(get_model_name "qwen3_0.6b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/loo/qwen3_0.6b.sh "$PAIR"
            fi
            
            # Check and run qwen3_1.7b
            MODEL_NAME=$(get_model_name "qwen3_1.7b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/loo/qwen3_1.7b.sh "$PAIR"
            fi
        fi
    done
done

# Train on all 3 datasets
ALL_DATASETS=$(IFS=,; echo "${DATASETS[*]}")
echo "Training on all datasets: $ALL_DATASETS"

MODEL_NAME=$(get_model_name "ds_r1_1.5b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/loo/ds_r1_1.5b.sh "$ALL_DATASETS"
fi

MODEL_NAME=$(get_model_name "qwen3_0.6b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/loo/qwen3_0.6b.sh "$ALL_DATASETS"
fi

MODEL_NAME=$(get_model_name "qwen3_1.7b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/loo/qwen3_1.7b.sh "$ALL_DATASETS"
fi

#STEP 5: Eval
python -m eval_detector.performance --config-name "loo_performance_psyscam_1458.yaml"
python -m eval_detector.performance --config-name "loo_performance_ephishllm_1000.yaml"
python -m eval_detector.performance --config-name "loo_performance_romance_scams_1000.yaml"
