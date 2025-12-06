# following hyperparams in https://github.com/hiyouga/LLaMA-Factory/blob/efb13b7483249ca2cc0149d7b99d33ae0ba514b8/examples/train_lora/llama3_lora_sft.yaml
export HF_HUB_CACHE="/data/huggingface_cache"
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path meta-llama/Llama-3.1-8B \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template llama3 \
    --flash_attn auto \
    --dataset_dir /home/eliwang/scam-detect/data/fine_tuning_data/psyscam_train_oss/psyscam_gpt_oss_120b_train \
    --dataset psyscam_gpt_oss_120b_train \
    --cutoff_len 8192 \
    --learning_rate 1.0e-4 \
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
    --output_dir llama_factory_saves/Llama3.1-8B/lora/llama3.1_8b \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 8 \
    --lora_dropout 0.05 \
    --lora_target all \
    --val_size 0.1 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --load_best_model_at_end True \
    --per_device_eval_batch_size 4 \
    --run_name llama3.1_8b

CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli export \
    --model_name_or_path meta-llama/Llama-3.1-8B \
    --adapter_name_or_path llama_factory_saves/Llama3.1-8B/lora/llama3.1_8b \
    --template llama3 \
    --export_dir /data/ollama_ft_models/llama3.1_8b \
    --export_size 1 \
    --export_device cpu \
    --export_legacy_format False \
    --trust_remote_code True

mkdir -p /data/ollama_ft_models/llama3.1_8b/gguf

python llama.cpp/convert_hf_to_gguf.py \
    --outfile /data/ollama_ft_models/llama3.1_8b/gguf/model.gguf \
    --outtype bf16 \
    /data/ollama_ft_models/llama3.1_8b

# remove the saved model (only keep the gguf file)
rm -rf llama_factory_saves/Llama3.1-8B

# write the Modelfile
cp train/fine_tuning_scripts/llama3.1_Modelfile_full_system_prompt /data/ollama_ft_models/llama3.1_8b/gguf/Modelfile

# load to ollama
cd /data/ollama_ft_models/llama3.1_8b/gguf
ollama create llama3.1_8b_distilled -f Modelfile