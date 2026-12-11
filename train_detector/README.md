# Train Detector

This directory contains the data preparation, teacher-inference, and supervised fine-tuning workflows for the scam detector models.

The main fine-tuning setup in this repo is a distillation-based detector pipeline:

1. Prepare evaluation datasets in `train.jsonl` format.
2. Run a teacher model to generate reasoning traces and labels.
3. Save each distilled dataset into `data/fine_tuning_data/distillation_sft_mixture_v1/`.
4. Fine-tune student models with LlamaFactory.
5. Export the fine-tuned models to GGUF and register them in Ollama.
6. Run detector evaluation configs.

## Shared Dataset Preparation for Distillation-Based FT

Both PsyScam fine-tuning and leave-one-out fine-tuning use the same distilled dataset preparation steps below.

### Step 1: Prepare the Datasets

Generate the detector evaluation datasets first:

```bash
python -m data.utils.load_and_save_romance
python -m data.utils.load_and_save_ephishllm
python -m data.utils.load_and_save_psyscam_hybrid
```

This produces dataset folders under `data/eval_datasets/...` with `train.jsonl` files used for both teacher inference and later evaluation.

### Step 2: Run Teacher Inference

Run teacher inference separately for each source dataset. The commands below use `ollama/gpt-oss:120b` as the teacher and save ShareGPT-style distilled data.

```bash
python -m train_detector.teacher_inference \
  --input_file "data/eval_datasets/psyscam_hybrid_1458/train.jsonl" \
  --output_file "temp/psyscam_teacher_output.jsonl" \
  --model "ollama/gpt-oss:120b" \
  --generation_schema "scam_classification_reasoning" \
  --cache_system_prompt \
  --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/psyscam" \
  --ds_name "v1_mixture_psyscam" \
  --filter_correct_only

python -m train_detector.teacher_inference \
  --input_file "data/eval_datasets/ephishllm_english_1000/train.jsonl" \
  --output_file "temp/ephishllm_teacher_output.jsonl" \
  --model "ollama/gpt-oss:120b" \
  --generation_schema "scam_classification_reasoning" \
  --cache_system_prompt \
  --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/ephishllm" \
  --ds_name "v1_mixture_ephishllm" \
  --filter_correct_only

python -m train_detector.teacher_inference \
  --input_file "data/eval_datasets/romance_scams_1000/train.jsonl" \
  --output_file "temp/romance_teacher_output.jsonl" \
  --model "ollama/gpt-oss:120b" \
  --generation_schema "scam_classification_reasoning" \
  --cache_system_prompt \
  --output_dir "data/fine_tuning_data/distillation_sft_mixture_v1/romance" \
  --ds_name "v1_mixture_romance" \
  --filter_correct_only
```

Each run writes a local dataset directory plus the distilled training file:

- `data/fine_tuning_data/distillation_sft_mixture_v1/psyscam/`
- `data/fine_tuning_data/distillation_sft_mixture_v1/ephishllm/`
- `data/fine_tuning_data/distillation_sft_mixture_v1/romance/`

### Step 3: Update `dataset_info.json`

The LOO fine-tuning scripts expect all dataset entries to be registered in:

- `data/fine_tuning_data/distillation_sft_mixture_v1/dataset_info.json`

After teacher inference, each dataset is first saved inside its own subdirectory with the default filename `data.json`:

- `data/fine_tuning_data/distillation_sft_mixture_v1/psyscam/data.json`
- `data/fine_tuning_data/distillation_sft_mixture_v1/ephishllm/data.json`
- `data/fine_tuning_data/distillation_sft_mixture_v1/romance/data.json`

Rename or copy those files into the shared dataset root using the dataset names expected by the training scripts:

```bash
cp data/fine_tuning_data/distillation_sft_mixture_v1/psyscam/data.json \
  data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_psyscam.json

cp data/fine_tuning_data/distillation_sft_mixture_v1/ephishllm/data.json \
  data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_ephishllm.json

cp data/fine_tuning_data/distillation_sft_mixture_v1/romance/data.json \
  data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_romance.json
```

After that, manually add the three dataset entries to `dataset_info.json` so LlamaFactory can resolve them from the shared dataset directory. The top-level dataset files should exist as:

- `data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_psyscam.json`
- `data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_ephishllm.json`
- `data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_romance.json`

Example `dataset_info.json` entries:

```json
{
  "v1_mixture_psyscam": {
    "file_name": "v1_mixture_psyscam.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  },
  "v1_mixture_romance": {
    "file_name": "v1_mixture_romance.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  },
  "v1_mixture_ephishllm": {
    "file_name": "v1_mixture_ephishllm.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  }
}
```

## PsyScam Fine-Tuning

This workflow uses the shared distillation dataset preparation above, then fine-tunes on the PsyScam distilled dataset only by running each script in `train_detector/fine_tuning_scripts/oss_distill_psyscam_id/`.

```bash
bash train_detector/fine_tuning_scripts/oss_distill_psyscam_id/psyscam_oss120b_to_ds_r1.sh
bash train_detector/fine_tuning_scripts/oss_distill_psyscam_id/psyscam_oss120b_to_gemma3_1b.sh
bash train_detector/fine_tuning_scripts/oss_distill_psyscam_id/psyscam_oss120b_to_llama3.2_1b.sh
bash train_detector/fine_tuning_scripts/oss_distill_psyscam_id/psyscam_oss120b_to_qwen3_0.6b.sh
bash train_detector/fine_tuning_scripts/oss_distill_psyscam_id/psyscam_oss120b_to_qwen3_1.7b.sh
```

## Leave-One-Out Fine-Tuning

This workflow also uses the shared distillation dataset preparation above.

The leave-one-out (LOO) experiment trains detector models on:

- all 3 pairwise combinations of:
  - `v1_mixture_psyscam`
  - `v1_mixture_romance`
  - `v1_mixture_ephishllm`
- the full 3-dataset mixture

The training scripts are:

- `train_detector/fine_tuning_scripts/loo/ds_r1_1.5b.sh`
- `train_detector/fine_tuning_scripts/loo/qwen3_0.6b.sh`
- `train_detector/fine_tuning_scripts/loo/qwen3_1.7b.sh`

These scripts:

- read datasets from `data/fine_tuning_data/distillation_sft_mixture_v1/`
- fine-tune with LoRA using `llamafactory-cli`
- export the merged model
- convert it to GGUF
- create an Ollama model with the generated name

### Step 4: Run LOO SFT

The loop below trains on every pair of datasets, then on the full 3-dataset mixture. It skips models that already exist in Ollama.

```bash
DATASETS=("v1_mixture_psyscam" "v1_mixture_romance" "v1_mixture_ephishllm")

model_exists() {
    ollama list | grep -q "^$1:"
}

get_model_name() {
    local prefix="$1"
    local datasets="$2"
    local suffix
    suffix=$(echo "$datasets" | sed 's/v1_mixture_//g' | sed 's/,/_/g')
    echo "${prefix}_${suffix}"
}

for i in "${!DATASETS[@]}"; do
    for j in "${!DATASETS[@]}"; do
        if [ "$i" -lt "$j" ]; then
            PAIR="${DATASETS[$i]},${DATASETS[$j]}"
            echo "Training on: $PAIR"

            MODEL_NAME=$(get_model_name "ds_r1_1.5b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/loo/ds_r1_1.5b.sh "$PAIR"
            fi

            MODEL_NAME=$(get_model_name "qwen3_0.6b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/loo/qwen3_0.6b.sh "$PAIR"
            fi

            MODEL_NAME=$(get_model_name "qwen3_1.7b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/loo/qwen3_1.7b.sh "$PAIR"
            fi
        fi
    done
done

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
```

Generated model names follow the dataset suffix automatically, for example:

- `ds_r1_1.5b_psyscam_romance`
- `qwen3_0.6b_psyscam_ephishllm`
- `qwen3_1.7b_psyscam_romance_ephishllm`

### Step 5: Evaluate

Run the detector evaluation configs after the models are available in Ollama:

```bash
python -m eval_detector.performance --config-name "loo_performance_psyscam_1458.yaml"
python -m eval_detector.performance --config-name "loo_performance_ephishllm_1000.yaml"
python -m eval_detector.performance --config-name "loo_performance_romance_scams_1000.yaml"
```

The config files live under `config/evals/`.

## Vanilla Fine-Tuning

Vanilla FT trains the detector directly on ground-truth scam labels instead of teacher-generated reasoning traces.

Compared with the distillation workflow:

- no teacher model inference is needed
- `train_detector.prepare_vanilla_ft_dataset` applies the prompt template directly
- the assistant target is the ground-truth JSON label, for example `{"scam": 1}`

### Step 1: Prepare the Datasets

Generate the detector evaluation datasets first:

```bash
python -m data.utils.load_and_save_romance
python -m data.utils.load_and_save_ephishllm
python -m data.utils.load_and_save_psyscam_hybrid
```

### Step 2: Prepare Vanilla FT Datasets from Ground Truth

Use `train_detector.prepare_vanilla_ft_dataset` to convert each dataset into ShareGPT format using the ground-truth label directly.

```bash
python -m train_detector.prepare_vanilla_ft_dataset \
  --input_file "data/eval_datasets/psyscam_hybrid_1458/train.jsonl" \
  --output_dir "data/fine_tuning_data/vanilla_sft_mixture_v1/psyscam" \
  --ds_name "vanilla_v1_mixture_psyscam"

python -m train_detector.prepare_vanilla_ft_dataset \
  --input_file "data/eval_datasets/ephishllm_english_1000/train.jsonl" \
  --output_dir "data/fine_tuning_data/vanilla_sft_mixture_v1/ephishllm" \
  --ds_name "vanilla_v1_mixture_ephishllm"

python -m train_detector.prepare_vanilla_ft_dataset \
  --input_file "data/eval_datasets/romance_scams_1000/train.jsonl" \
  --output_dir "data/fine_tuning_data/vanilla_sft_mixture_v1/romance" \
  --ds_name "vanilla_v1_mixture_romance"
```

The default template in `train_detector.prepare_vanilla_ft_dataset` is `simple_classification_prompt`.

### Step 3: Update `dataset_info.json`

As with the distillation workflow, register all vanilla datasets in the shared LlamaFactory dataset index:

- `data/fine_tuning_data/vanilla_sft_mixture_v1/dataset_info.json`

Expected dataset entries:

- `vanilla_v1_mixture_psyscam`
- `vanilla_v1_mixture_ephishllm`
- `vanilla_v1_mixture_romance`

Example entries:

```json
{
  "vanilla_v1_mixture_psyscam": {
    "file_name": "vanilla_v1_mixture_psyscam.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  },
  "vanilla_v1_mixture_romance": {
    "file_name": "vanilla_v1_mixture_romance.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  },
  "vanilla_v1_mixture_ephishllm": {
    "file_name": "vanilla_v1_mixture_ephishllm.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  }
}
```

### Step 4: Run Vanilla LOO SFT

The following loop mirrors the distillation LOO experiment, but trains on the vanilla ground-truth datasets.

```bash
DATASETS=("vanilla_v1_mixture_psyscam" "vanilla_v1_mixture_romance" "vanilla_v1_mixture_ephishllm")

model_exists() {
    ollama list | grep -q "^$1:"
}

get_model_name() {
    local prefix="$1"
    local datasets="$2"
    local suffix
    suffix=$(echo "$datasets" | sed 's/v1_mixture_//g' | sed 's/,/_/g')
    echo "${prefix}_${suffix}"
}

for i in "${!DATASETS[@]}"; do
    for j in "${!DATASETS[@]}"; do
        if [ "$i" -lt "$j" ]; then
            PAIR="${DATASETS[$i]},${DATASETS[$j]}"
            echo "Training on: $PAIR"

            MODEL_NAME=$(get_model_name "ds_r1_1.5b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/ds_r1_1.5b.sh "$PAIR"
            fi

            MODEL_NAME=$(get_model_name "qwen3_0.6b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_0.6b.sh "$PAIR"
            fi

            MODEL_NAME=$(get_model_name "qwen3_1.7b" "$PAIR")
            if model_exists "$MODEL_NAME"; then
                echo "Skipping $MODEL_NAME (already exists in ollama)"
            else
                bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_1.7b.sh "$PAIR"
            fi
        fi
    done
done

ALL_DATASETS=$(IFS=,; echo "${DATASETS[*]}")
echo "Training on all datasets: $ALL_DATASETS"

MODEL_NAME=$(get_model_name "ds_r1_1.5b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/ds_r1_1.5b.sh "$ALL_DATASETS"
fi

MODEL_NAME=$(get_model_name "qwen3_0.6b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_0.6b.sh "$ALL_DATASETS"
fi

MODEL_NAME=$(get_model_name "qwen3_1.7b" "$ALL_DATASETS")
if model_exists "$MODEL_NAME"; then
    echo "Skipping $MODEL_NAME (already exists in ollama)"
else
    bash train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/qwen3_1.7b.sh "$ALL_DATASETS"
fi
```

### Step 5: Evaluate

Evaluate the resulting models with the same LOO configs:

```bash
python -m eval_detector.performance --config-name "loo_performance_psyscam_1458.yaml"
python -m eval_detector.performance --config-name "loo_performance_ephishllm_1000.yaml"
python -m eval_detector.performance --config-name "loo_performance_romance_scams_1000.yaml"
```

## Notes

- The LOO scripts currently use `CUDA_VISIBLE_DEVICES=2,3`.
- All three LOO scripts read from the shared dataset directory `data/fine_tuning_data/distillation_sft_mixture_v1/`.
- The scripts export GGUF files under `/data/ollama_ft_models/<model_name>/gguf/`.
- The scripts remove intermediate `llama_factory_saves/...` checkpoints after export and then call `ollama create`.
- `train_detector/prepare_vanilla_ft_dataset.py` is present in this repo and prepares vanilla ShareGPT datasets from ground-truth labels.
- The vanilla LOO loop above uses the scripts in `train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/`.
- `train_detector/train_detectors.sh` runs the same recipes in the paper's pinned environment (`bash setup.sh --train`), with the GPU list and output paths as options.
- If you want to train a single model manually, you can invoke any LOO script directly with a comma-separated dataset list, for example:

```bash
bash train_detector/fine_tuning_scripts/loo/qwen3_0.6b.sh \
  "v1_mixture_psyscam,v1_mixture_romance"
```
