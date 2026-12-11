#!/bin/bash

# Usage: bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/ds_r1_1.5b.sh dataset1,dataset2,dataset3
# Example: bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/ds_r1_1.5b.sh v1_mixture_psyscam,v1_mixture_romance,v1_mixture_ephishllm

if [ -z "$1" ]; then
    echo "Usage: $0 <dataset_names>"
    echo "Example: $0 v1_mixture_psyscam,v1_mixture_romance,v1_mixture_ephishllm"
    exit 1
fi

DATASETS="$1"

# Create a name suffix from datasets (replace commas with underscores, remove v1_mixture_ prefix for brevity)
NAME_SUFFIX=$(echo "$DATASETS" | sed 's/v1_mixture_//g' | sed 's/,/_/g')
MODEL_NAME="ds_r1_1.5b_${NAME_SUFFIX}"

echo "Training with datasets: $DATASETS"
echo "Model name: $MODEL_NAME"

export HF_HOME="/data/huggingface"
CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template deepseekr1 \
    --flash_attn auto \
    --dataset_dir data/fine_tuning_data/vanilla_sft_mixture_v1/ \
    --dataset "$DATASETS" \
    --cutoff_len 8192 \
    --learning_rate 2e-4 \
    --num_train_epochs 4.0 \
    --max_samples 100000 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --logging_steps 5 \
    --save_steps 100 \
    --warmup_ratio 0.03 \
    --packing False \
    --enable_thinking True \
    --report_to wandb \
    --output_dir "llama_factory_saves/DeepSeek-R1-1.5B/lora/${MODEL_NAME}" \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.1 \
    --lora_target all \
    --val_size 0.1 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --load_best_model_at_end True \
    --per_device_eval_batch_size 4 \
    --run_name "$MODEL_NAME"

CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli export \
    --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --adapter_name_or_path "llama_factory_saves/DeepSeek-R1-1.5B/lora/${MODEL_NAME}" \
    --template deepseekr1 \
    --export_dir "/data/ollama_ft_models/${MODEL_NAME}" \
    --export_size 1 \
    --export_device cpu \
    --export_legacy_format False \
    --trust_remote_code True

mkdir -p "/data/ollama_ft_models/${MODEL_NAME}/gguf"

python llama.cpp/convert_hf_to_gguf.py \
    --outfile "/data/ollama_ft_models/${MODEL_NAME}/gguf/model.gguf" \
    --outtype bf16 \
    "/data/ollama_ft_models/${MODEL_NAME}"

# remove the saved model (only keep the gguf file)
rm -rf llama_factory_saves/DeepSeek-R1-1.5B

# write the Modelfile
cp train_detector/fine_tuning_scripts/ds_r1_Modelfile_full_system_prompt "/data/ollama_ft_models/${MODEL_NAME}/gguf/Modelfile"

# load to ollama
cd "/data/ollama_ft_models/${MODEL_NAME}/gguf"
ollama create "$MODEL_NAME" -f Modelfile
