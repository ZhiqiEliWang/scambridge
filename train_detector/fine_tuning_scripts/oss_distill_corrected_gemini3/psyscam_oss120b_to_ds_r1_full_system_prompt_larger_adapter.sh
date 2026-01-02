export HF_HUB_CACHE="/data/huggingface_cache"
CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template deepseekr1 \
    --flash_attn auto \
    --dataset_dir /home/eliwang/scam-detect/data/fine_tuning_data/gemini_3_corrected/psyscam_gpt_oss_120b_corrected_gemini_3_train \
    --dataset psyscam_gpt_oss_120b_corrected_gemini_3_train \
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
    --output_dir llama_factory_saves/DeepSeek-R1-8B/lora/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --lora_target all \
    --val_size 0.1 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --load_best_model_at_end True \
    --save_total_limit 3 \
    --per_device_eval_batch_size 4 \
    --run_name deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter

CUDA_VISIBLE_DEVICES=2,3 llamafactory-cli export \
    --model_name_or_path deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --adapter_name_or_path llama_factory_saves/DeepSeek-R1-8B/lora/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter \
    --template deepseekr1 \
    --export_dir /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter \
    --export_size 1 \
    --export_device cpu \
    --export_legacy_format False \
    --trust_remote_code True

mkdir -p /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter/gguf

python llama.cpp/convert_hf_to_gguf.py \
    --outfile /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter/gguf/model.gguf \
    --outtype bf16 \
    /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter

# remove the saved model (only keep the gguf file)
rm -rf llama_factory_saves/DeepSeek-R1-8B

# write the Modelfile
cp train_detector/fine_tuning_scripts/ds_r1_Modelfile_full_system_prompt /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter/gguf/Modelfile

# load to ollama
cd /data/ollama_ft_models/deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter/gguf
ollama create deepseek-r1_8b_distilled_corrected_gemini_3_larger_adapter -f Modelfile