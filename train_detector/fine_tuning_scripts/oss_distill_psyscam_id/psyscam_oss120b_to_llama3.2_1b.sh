export HF_HUB_CACHE="/data/huggingface_cache"
CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path meta-llama/Llama-3.2-1B-Instruct \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template llama3 \
    --flash_attn auto \
    --dataset_dir /home/eliwang/scam-detect/data/fine_tuning_data/distillation_sft_mixture_v1/ \
    --dataset v1_mixture_psyscam \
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
    --output_dir /data/llamafactory_adapters/llama3.2_1b_psyscam \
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
    --run_name llama3.2_1b_psyscam

CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli export \
    --model_name_or_path meta-llama/Llama-3.2-1B-Instruct \
    --adapter_name_or_path /data/llamafactory_adapters/llama3.2_1b_psyscam \
    --template llama3 \
    --export_dir /data/ollama_ft_models/llama3.2_1b_psyscam \
    --export_size 1 \
    --export_device cpu \
    --export_legacy_format False \
    --trust_remote_code True

mkdir -p /data/ollama_ft_models/llama3.2_1b_psyscam/gguf

python llama.cpp/convert_hf_to_gguf.py \
    --outfile /data/ollama_ft_models/llama3.2_1b_psyscam/gguf/model.gguf \
    --outtype bf16 \
    /data/ollama_ft_models/llama3.2_1b_psyscam

# remove the saved model (only keep the gguf file)
rm -rf /data/llamafactory_adapters/llama3.2_1b_psyscam

# write the Modelfile
cp train_detector/fine_tuning_scripts/llama3_Modelfile_full_system_prompt /data/ollama_ft_models/llama3.2_1b_psyscam/gguf/Modelfile

# load to ollama
cd /data/ollama_ft_models/llama3.2_1b_psyscam/gguf
ollama create llama3.2_1b_psyscam -f Modelfile