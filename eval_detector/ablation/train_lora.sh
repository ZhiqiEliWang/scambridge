#!/usr/bin/env bash
# Train one distillation-ablation adapter with the paper's LoRA recipe (r16, alpha 32, dropout 0.1, lr 2e-4, 4 epochs,
# best epoch on a 10% validation split; effective batch 64 = 4 x 16 on one GPU, as the paper's 2 GPUs x 4 x 8) in the
# paper's LLaMA-Factory environment (.venv-train: bash setup.sh --train). The adapter is kept, not merged: vLLM
# serves it on top of the base model (main_exp_scripts/lib/serve.sh: serve_lora).
#
#   bash eval_detector/ablation/train_lora.sh <adapter> <dataset dir> <output dir>
#     <adapter>      qwen3_<0.6b|1.7b>_<condition>, e.g. qwen3_0.6b_loo_c8; trains on ablation_<condition>
#     <dataset dir>  the training sets written by python -m eval_detector.ablation.build_datasets
#   The GPU is CUDA_VISIBLE_DEVICES. DRY_RUN=1 prints the command instead of running it.
#   Skips an adapter whose <output dir>/adapter_model.safetensors exists.
set -euo pipefail
NAME=$1 DATA=$2 OUT=$3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV=${TRAIN_VENV:-$ROOT/.venv-train}
# base model @ revision, as train_detector/train_detectors.sh
case $NAME in
  qwen3_0.6b_*) BASE=Qwen/Qwen3-0.6B REV=c1899de289a04d12100db370d81485cdf75e47ca ;;
  qwen3_1.7b_*) BASE=Qwen/Qwen3-1.7B REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e ;;
  *) echo "adapter must be qwen3_0.6b_<condition> or qwen3_1.7b_<condition>, got $NAME" >&2; exit 1 ;;
esac
COND=${NAME#qwen3_*b_}
if [[ -f $OUT/adapter_model.safetensors ]]; then echo "[$NAME] adapter exists in $OUT, skipping"; exit 0; fi

CMD=("$VENV/bin/llamafactory-cli" train
  --stage sft --do_train True --model_name_or_path "$BASE" --model_revision "$REV"
  --preprocessing_num_workers 16 --finetuning_type lora --template qwen3 --flash_attn auto
  --dataset_dir "$DATA" --dataset "ablation_$COND" --cutoff_len 8192
  --learning_rate 2e-4 --num_train_epochs 4.0 --max_samples 100000
  --per_device_train_batch_size 4 --gradient_accumulation_steps 16
  --lr_scheduler_type cosine --max_grad_norm 1.0 --logging_steps 5 --warmup_ratio 0.03
  --packing False --enable_thinking True --report_to none --output_dir "$OUT" --overwrite_output_dir True
  --bf16 True --plot_loss True --trust_remote_code True --include_num_input_tokens_seen True
  --optim adamw_torch --lora_rank 16 --lora_alpha 32 --lora_dropout 0.1 --lora_target all
  --val_size 0.1 --save_strategy epoch --eval_strategy epoch --load_best_model_at_end True
  --per_device_eval_batch_size 4 --run_name "$NAME")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "${CMD[@]}"; echo
  exit 0
fi
[[ -x $VENV/bin/llamafactory-cli ]] || { echo "training env missing; run: bash setup.sh --train" >&2; exit 1; }
[[ -f $DATA/ablation_$COND.json ]] || { echo "missing $DATA/ablation_$COND.json" >&2; exit 1; }
WANDB_DISABLED=true "${CMD[@]}"
# keep the best adapter at the top level, drop the per-epoch checkpoints
test -f "$OUT/adapter_model.safetensors"
rm -rf "$OUT"/checkpoint-*
echo "[$NAME] done"
