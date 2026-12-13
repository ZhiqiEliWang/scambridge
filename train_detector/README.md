# Training

By default `train_detectors.sh` offers 12 targets using the public data. After [applying the gated Romance patch](../README.md#reviewer-quick-start), append `--with-romance` to list or run all 30 original targets where permitted. The three Vanilla FT baselines trained on all three datasets have training recipes only. Run commands from the repository root.

```bash
bash setup.sh --train
bash data/download_training_data.sh
bash train_detector/train_detectors.sh list
bash train_detector/train_detectors.sh --gpus 0 qwen3_0.6b_psyscam
```

Select an individual tag from `list`, a group, or `all`:

| Target | Models |
| --- | --- |
| `table1` | Five PsyScam detectors |
| `table2` | PsyScam + EPhishLLM detectors and Vanilla FT baselines by default. The full mode includes all three dataset pairs. |
| `loo-full` | Three-dataset detectors and Vanilla FT baselines (requires `--with-romance`) |
| `explainer` | Qwen3-0.6B explanation model |
| `all` | All targets available in the selected mode |

```bash
bash train_detector/train_detectors.sh --gpus 0,1 table2
bash train_detector/train_detectors.sh --gpus 0 explainer
bash train_detector/train_detectors.sh --dry-run --gpus 0 all
```

Training uses the pinned base-model revisions, LLaMA-Factory commit and package versions in `train_detectors.sh`, `setup_train_env.sh` and `requirements-train.txt`. The shared recipe is LoRA rank 16, alpha 32, dropout 0.1, AdamW, learning rate 2e-4, four epochs and effective batch size 64. The checkpoint with lowest validation loss on a 10% split is exported. Gemma3 and Llama3.2 require Hugging Face license acceptance and `HF_TOKEN`.

The script adjusts gradient accumulation to preserve batch size when `--gpus` or `--micro-batch` changes. `--smoke` runs one optimizer step on 16 examples per source dataset, with outputs isolated under `outputs/smoke/`.

```bash
bash train_detector/train_detectors.sh --gpus 0 --smoke qwen3_0.6b_psyscam
```

## Outputs

Training logs and adapters go to `outputs/train/<tag>/`. Merged checkpoints go to `models/retrained/<tag>/`, with BF16 GGUF files and their Modelfiles in `gguf/`. `--out` changes the training output root; `LOCAL_MODELS` changes the checkpoint export root. `--ollama` also registers the exported model in a running Ollama server.

Reproduction scripts with `--mode rerun` automatically use checkpoints in `models/retrained/` when present. Otherwise they download the released checkpoints. Detector Modelfiles are in `train_detector/modelfiles/`; the explainer Modelfile is in `train_explainer/`.

Recorded training times are listed by `list`. The original runs used two RTX PRO 6000 GPUs; all 30 targets take roughly 2.2 hours of training plus export and about 160 GB of output storage. GPU training is not bitwise deterministic.

## Training data

Training files live under `data/fine_tuning_data/`. The Romance patch restores the original training mixtures. The [data-use conditions](../DATA_LICENSES.md) apply to all gated inputs.

| Data | Location under `data/fine_tuning_data/` |
| --- | --- |
| Correct teacher traces | `distillation_sft_mixture_v1/` |
| Unfiltered teacher traces | `distillation_sft_mixture_v1_no_filter/` |
| Ground-truth scam labels | `vanilla_sft_mixture_v1/` |
| Explanation targets | `explainer_sft/` |

To rebuild the label-only datasets from public splits in `outputs/vanilla_sft_mixture_v1/`, run the command below. To include the gated split, first apply the Romance patch and append `--with-romance --out outputs/with-romance/vanilla_sft_mixture_v1`.

```bash
python -m train_detector.prepare_vanilla_mixture
```

To generate new teacher traces, first serve the teacher model, then run `teacher_inference.py`. For example:

```bash
python -m train_detector.teacher_inference --input_file data/eval_datasets/psyscam_hybrid_1458/train.jsonl --output_file outputs/teacher/psyscam.jsonl --model ollama/gpt-oss:120b --generation_schema scam_classification_reasoning --cache_system_prompt --output_dir outputs/teacher/datasets --ds_name v1_mixture_psyscam --filter_correct_only
```

This writes raw predictions plus `data.json`, `ids.json` and a LLaMA-Factory `dataset_info.json` under `outputs/teacher/datasets/v1_mixture_psyscam/`. Use `--no_filter_correct_only` for unfiltered traces. Newly generated traces can differ from the released data and will not satisfy the paper-input checksums. Use `train_explainer.prepare_data` to generate new explanation targets through the commercial API.

## Evaluation

```bash
bash main_exp_scripts/table1_detection.sh --mode rerun --gpu 0
bash main_exp_scripts/table2_ood_loo.sh --mode rerun --gpu 0
bash main_exp_scripts/table8_explainer_quality.sh --mode rerun --gpu 0
```

See the root [README](../README.md) for inference setup, hardware requirements and the complete result-to-command table.
