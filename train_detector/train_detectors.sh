#!/usr/bin/env bash
# Train and export the released detector/explainer checkpoints. See train_detector/README.md.
# Usage: bash train_detector/train_detectors.sh [options] <tag|group|all|list>...
# Groups: table1, table2, loo-full, explainer. `list` prints targets and recorded training times.
# --with-romance  Enable targets that use the gated training data (default: --no-romance).
# --gpus LIST      GPU indices, e.g. 0,1 (default 0); cpu is supported only with --smoke.
# --micro-batch N  Per-GPU batch size (default 4); accumulation preserves effective batch 64.
# --ollama         Register exported GGUF models in a running Ollama server.
# --smoke          One optimizer step on 16 examples; writes to outputs/smoke/.
# --dry-run        Print commands without training or exporting.
# --out DIR        Training output root (default outputs/).
# LOCAL_MODELS changes the checkpoint export root (default models/retrained/).
# Gemma3/Llama3.2 require Hugging Face license acceptance and HF_TOKEN.
for a in "$@"; do [[ $a == -h || $a == --help ]] && { sed -n '2,/^[^#]/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0; }; done
source "$(dirname "${BASH_SOURCE[0]}")/../main_exp_scripts/lib/common.sh"
parse_args "$@"

VENV=${TRAIN_VENV:-$ROOT/.venv-train}
FT=data/fine_tuning_data

# base model (Hugging Face id @ revision used in Dec 2025), chat template, Ollama Modelfile
declare -A BASE=(
  [qwen3_0.6b]=Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca
  [qwen3_1.7b]=Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
  [ds_r1_1.5b]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B@ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562
  [gemma3_1b]=google/gemma-3-1b-it@dcc83ea841ab6100d6b47a070329e1ba4cf78752
  [llama3.2_1b]=meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6
)
declare -A TEMPLATE=([qwen3_0.6b]=qwen3 [qwen3_1.7b]=qwen3 [ds_r1_1.5b]=deepseekr1 [gemma3_1b]=gemma3 [llama3.2_1b]=llama3)
declare -A MODELFILE=(
  [qwen3_0.6b]=train_detector/modelfiles/qwen3.Modelfile
  [qwen3_1.7b]=train_detector/modelfiles/qwen3.Modelfile
  [ds_r1_1.5b]=train_detector/modelfiles/ds_r1.Modelfile
  [gemma3_1b]=train_detector/modelfiles/gemma3.Modelfile
  [llama3.2_1b]=train_detector/modelfiles/llama3.Modelfile
)

# One line per paper checkpoint: tag, group, base, training datasets, options beyond the shared recipe
# (lr 2e-4, 4 epochs, LoRA r16/alpha32/dropout 0.1, effective batch 64), paper training time (s, W&B).
# table1 = Table 1 (in-domain), table2 = Table 2 (leave-one-out: the tag names the TRAINING datasets),
# loo-full = trained on all three datasets (ID rows of config/evals/loo_*.yaml), explainer = user study.
TARGETS="
qwen3_0.6b_psyscam             table1 qwen3_0.6b  v1_mixture_psyscam  - 296
qwen3_1.7b_psyscam             table1 qwen3_1.7b  v1_mixture_psyscam  - 387
deepseek-r1_1.5b_psyscam       table1 ds_r1_1.5b  v1_mixture_psyscam  keep=3 224
gemma3_1b_psyscam              table1 gemma3_1b   v1_mixture_psyscam  - 191
llama3.2_1b_psyscam            table1 llama3.2_1b v1_mixture_psyscam  - 166
qwen3_0.6b_romance_ephishllm   table2 qwen3_0.6b  v1_mixture_romance,v1_mixture_ephishllm - 236
qwen3_1.7b_romance_ephishllm   table2 qwen3_1.7b  v1_mixture_romance,v1_mixture_ephishllm - 364
ds_r1_1.5b_romance_ephishllm   table2 ds_r1_1.5b  v1_mixture_romance,v1_mixture_ephishllm - 321
qwen3_0.6b_psyscam_romance     table2 qwen3_0.6b  v1_mixture_psyscam,v1_mixture_romance - 513
qwen3_1.7b_psyscam_romance     table2 qwen3_1.7b  v1_mixture_psyscam,v1_mixture_romance - 457
ds_r1_1.5b_psyscam_romance     table2 ds_r1_1.5b  v1_mixture_psyscam,v1_mixture_romance - 399
qwen3_0.6b_psyscam_ephishllm   table2 qwen3_0.6b  v1_mixture_psyscam,v1_mixture_ephishllm - 272
qwen3_1.7b_psyscam_ephishllm   table2 qwen3_1.7b  v1_mixture_psyscam,v1_mixture_ephishllm - 419
ds_r1_1.5b_psyscam_ephishllm   table2 ds_r1_1.5b  v1_mixture_psyscam,v1_mixture_ephishllm - 370
qwen3_0.6b_vanilla_romance_vanilla_ephishllm table2 qwen3_0.6b vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 100
qwen3_1.7b_vanilla_romance_vanilla_ephishllm table2 qwen3_1.7b vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 124
ds_r1_1.5b_vanilla_romance_vanilla_ephishllm table2 ds_r1_1.5b vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 111
qwen3_0.6b_vanilla_psyscam_vanilla_romance   table2 qwen3_0.6b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance - 122
qwen3_1.7b_vanilla_psyscam_vanilla_romance   table2 qwen3_1.7b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance - 155
ds_r1_1.5b_vanilla_psyscam_vanilla_romance   table2 ds_r1_1.5b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance - 139
qwen3_0.6b_vanilla_psyscam_vanilla_ephishllm table2 qwen3_0.6b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_ephishllm - 110
qwen3_1.7b_vanilla_psyscam_vanilla_ephishllm table2 qwen3_1.7b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_ephishllm - 121
ds_r1_1.5b_vanilla_psyscam_vanilla_ephishllm table2 ds_r1_1.5b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_ephishllm - 109
qwen3_0.6b_psyscam_romance_ephishllm loo-full qwen3_0.6b v1_mixture_psyscam,v1_mixture_romance,v1_mixture_ephishllm - 400
qwen3_1.7b_psyscam_romance_ephishllm loo-full qwen3_1.7b v1_mixture_psyscam,v1_mixture_romance,v1_mixture_ephishllm - 615
ds_r1_1.5b_psyscam_romance_ephishllm loo-full ds_r1_1.5b v1_mixture_psyscam,v1_mixture_romance,v1_mixture_ephishllm - 539
qwen3_0.6b_vanilla_psyscam_vanilla_romance_vanilla_ephishllm loo-full qwen3_0.6b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 165
qwen3_1.7b_vanilla_psyscam_vanilla_romance_vanilla_ephishllm loo-full qwen3_1.7b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 202
ds_r1_1.5b_vanilla_psyscam_vanilla_romance_vanilla_ephishllm loo-full ds_r1_1.5b vanilla_v1_mixture_psyscam,vanilla_v1_mixture_romance,vanilla_v1_mixture_ephishllm - 181
qwen3_0.6b_explainer           explainer qwen3_0.6b gpt_5.1_no_reasoning thinking=False,modelfile=train_explainer/qwen3_Modelfile_explainer 87
"

if (( ! SCAMBRIDGE_WITH_ROMANCE )); then
  TARGETS=$(grep -v romance <<< "$TARGETS")
fi

GPUS=0 MICRO=4 OLLAMA=0 SMOKE=0 DRY=0 WANTED=()
set -- "${EXTRA_ARGS[@]}"
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --micro-batch) MICRO=$2; shift 2 ;;
    --ollama) OLLAMA=1; shift ;;
    --no-ollama) OLLAMA=0; shift ;;
    --smoke) SMOKE=1; OLLAMA=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) WANTED+=("$1"); shift ;;
  esac
done
(( ${#WANTED[@]} )) || die "no target given (see --help)"

if (( ! SCAMBRIDGE_WITH_ROMANCE )); then
  for w in "${WANTED[@]}"; do
    [[ $w != *romance* && $w != loo-full ]] || die "$w requires --with-romance and the gated archive."
  done
fi
if [[ ${WANTED[*]} == list ]]; then
  printf '%-60s %-9s %-11s %-6s %s\n' tag group base paper options
  while read -r tag group fam ds opts secs; do
    [[ -n $tag ]] && printf '%-60s %-9s %-11s %4ss  %s\n' "$tag" "$group" "$fam" "$secs" "$opts"
  done <<< "$TARGETS"
  exit 0
fi

if [[ $GPUS == cpu ]]; then
  (( SMOKE )) || die "--gpus cpu is only for --smoke"
  NGPU=1
else
  NGPU=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
fi
MODELS_DIR=${LOCAL_MODELS:-$ROOT/models/retrained} TRAIN_DIR=$OUT_DIR/train
(( SMOKE )) && MODELS_DIR=$OUT_DIR/smoke/models TRAIN_DIR=$OUT_DIR/smoke/train

run() {
  if (( DRY )); then printf '%q ' "$@"; echo; else "$@"; fi
}

dataset_dir() {
  case $1 in
    vanilla_*) echo $FT/vanilla_sft_mixture_v1 ;;
    v1_mixture_*) echo $FT/distillation_sft_mixture_v1 ;;
    gpt_5.1_no_reasoning) echo $FT/explainer_sft ;;
  esac
}

check_inputs() {
  [[ -x $VENV/bin/llamafactory-cli ]] || die "training env missing; run: bash setup.sh --train"
  if (( OLLAMA && ! DRY )); then
    command -v ollama >/dev/null && ollama list >/dev/null \
      || die "Ollama is not running (start it, or drop --ollama)"
  fi
  if (( ! SCAMBRIDGE_WITH_ROMANCE )); then bash data/download_training_data.sh; fi
}

# train_one <tag> <base> <datasets> <options>
train_one() {
  local tag=$1 fam=$2 datasets=$3 opts=$4
  local lr=2e-4 epochs=4.0 rank=16 alpha=32 dropout=0.1 batch=64 thinking=True keep=
  local modelfile=${MODELFILE[$fam]} kv
  [[ $opts == - ]] || for kv in ${opts//,/ }; do local "$kv"; done
  local base=${BASE[$fam]%@*} rev=${BASE[$fam]#*@} template=${TEMPLATE[$fam]}
  local out=$TRAIN_DIR/$tag export_dir=$MODELS_DIR/$tag
  local accum=$(( batch / (MICRO * NGPU) ))
  (( accum * MICRO * NGPU == batch )) || die "effective batch $batch is not divisible by $MICRO x $NGPU GPUs"
  local extra=(--bf16 True)
  [[ -n $keep ]] && extra+=(--save_total_limit "$keep")
  (( SMOKE )) && extra+=(--max_steps 1 --max_samples 16)
  if [[ $GPUS == cpu ]]; then
    extra[1]=False
    export CUDA_VISIBLE_DEVICES=
  else
    export CUDA_VISIBLE_DEVICES=$GPUS
  fi
  export WANDB_DISABLED=true

  if [[ ! -f $out/adapter_model.safetensors ]]; then
    step "$tag: train on $datasets ($NGPU x $MICRO x $accum = batch $batch, lr $lr, $epochs epochs, r$rank)" \
      run "$VENV/bin/llamafactory-cli" train \
      --stage sft --do_train True --model_name_or_path "$base" --model_revision "$rev" \
      --preprocessing_num_workers 16 --finetuning_type lora --template "$template" --flash_attn auto \
      --dataset_dir "$(dataset_dir "${datasets%%,*}")" --dataset "$datasets" --cutoff_len 8192 \
      --learning_rate "$lr" --num_train_epochs "$epochs" --max_samples 100000 \
      --per_device_train_batch_size "$MICRO" --gradient_accumulation_steps "$accum" \
      --lr_scheduler_type cosine --max_grad_norm 1.0 --logging_steps 5 --save_steps 100 --warmup_ratio 0.03 \
      --packing False --enable_thinking "$thinking" --report_to none --output_dir "$out" --overwrite_output_dir True \
      --plot_loss True --trust_remote_code True --ddp_timeout 180000000 --include_num_input_tokens_seen True \
      --optim adamw_torch --lora_rank "$rank" --lora_alpha "$alpha" --lora_dropout "$dropout" --lora_target all \
      --val_size 0.1 --save_strategy epoch --eval_strategy epoch --load_best_model_at_end True \
      --per_device_eval_batch_size "$MICRO" --run_name "$tag" "${extra[@]}"
    run rm -rf "$out"/checkpoint-*
  fi
  if [[ ! -f $export_dir/config.json ]]; then
    step "$tag: merge the adapter into $export_dir" run "$VENV/bin/llamafactory-cli" export \
      --model_name_or_path "$base" --model_revision "$rev" --adapter_name_or_path "$out" --template "$template" \
      --export_dir "$export_dir" --export_size 1 --export_device cpu --export_legacy_format False --infer_dtype bfloat16 \
      --trust_remote_code True
  fi
  if [[ ! -f $export_dir/gguf/model.gguf ]]; then
    run mkdir -p "$export_dir/gguf"
    step "$tag: convert to GGUF" run "$VENV/bin/python" llama.cpp/convert_hf_to_gguf.py \
      --outfile "$export_dir/gguf/model.gguf" --outtype bf16 "$export_dir"
  fi
  run cp "$modelfile" "$export_dir/gguf/Modelfile"
  (( DRY )) || printf '#!/bin/bash\ncd gguf\nollama create %s -f Modelfile\n' "$tag" > "$export_dir/load_model.sh"
  if (( OLLAMA )); then
    step "$tag: register in Ollama as $tag:latest" run bash -c "cd '$export_dir/gguf' && ollama create '$tag' -f Modelfile"
  fi
  log "$tag: done -> $export_dir"
}

check_inputs
n=0
while read -r tag group fam ds opts secs; do
  [[ -n $tag ]] || continue
  for w in "${WANTED[@]}"; do
    if [[ $w == all || $w == "$tag" || $w == "$group" ]]; then
      n=$((n + 1))
      log "=== $tag (paper run: ${secs}s of training)"
      train_one "$tag" "$fam" "$ds" "$opts" < /dev/null
      break
    fi
  done
done <<< "$TARGETS"
(( n )) || die "no target matches '${WANTED[*]}' (run with: list)"
log "trained $n model(s) in $(elapsed); outputs in $MODELS_DIR"
