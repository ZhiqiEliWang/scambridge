export HF_HUB_CACHE="/data/huggingface_cache"
CUDA_VISIBLE_DEVICES=1 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path Qwen/Qwen3-0.6B \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template qwen3 \
    --flash_attn auto \
    --dataset_dir /home/eliwang/scam-detect/data/fine_tuning_data/psyscam_train_oss/psyscam_gpt_oss_120b_train \
    --dataset psyscam_gpt_oss_120b_train \
    --cutoff_len 8192 \
    --learning_rate 5e-4 \
    --num_train_epochs 6.0 \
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
    --output_dir llama_factory_saves/Qwen3-0.6B-Thinking/lora/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --lora_target all \
    --val_size 0.1 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --load_best_model_at_end True \
    --per_device_eval_batch_size 4
    --run_name qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter

CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli export \
    --model_name_or_path Qwen/Qwen3-0.6B \
    --adapter_name_or_path llama_factory_saves/Qwen3-0.6B-Thinking/lora/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter \
    --template qwen3 \
    --export_dir /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter \
    --export_size 1 \
    --export_device cpu \
    --export_legacy_format False \
    --trust_remote_code True

mkdir -p /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter/gguf

python llama.cpp/convert_hf_to_gguf.py \
    --outfile /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter/gguf/model.gguf \
    --outtype bf16 \
    /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter

# remove the saved model (only keep the gguf file)
rm -rf llama_factory_saves/Qwen3-0.6B-Thinking

# write the Modelfile
cp train/fine_tuning_scripts/qwen3_Modelfile_full_system_prompt /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter/gguf/Modelfile

# load to ollama
cd /data/ollama_ft_models/qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter/gguf
ollama create qwen3_0.6b_distilled_full_system_prompt_even_larger_adapter -f Modelfile