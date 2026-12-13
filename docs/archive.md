# ScamBridge archive

Start with the [reviewer quick start](../README.md#reviewer-quick-start). The default CPU workflow uses the inputs included in the Zenodo archive. Setup requires internet access for software dependencies. The single-message demo downloads two small models on first use.

## Data and code

| Material | Location | Contents |
| --- | --- | --- |
| Training and evaluation | `train_detector/`, `train_explainer/`, `eval_detector/`, `eval_explainer/` | Scripts, prompts, configurations and scoring code |
| Romance | `data/romance.jsonl` | 500 public ScamDigger examples. The patch restores both full splits under `data/eval_datasets/romance_scams_1000/`. |
| PsyScam | `data/hybrid_data/clean_psyscam_hybrid.jsonl` | 729 scam and 729 generated legitimate messages |
| Other benchmarks | `data/eval_datasets/` | ePhishLLM, SmishX and PsyScam splits |
| Training inputs | `data/fine_tuning_data/` | Teacher traces, training examples, labels and split metadata |
| Predictions and measurements | `results/` and `on_device/` | Released outputs, baseline results and deployment measurements |
| User study | `user_study/` | Task source, stimuli, questionnaires, hashed response files and analysis for 196 participants after screening |

The public archive contains [27 training files](../train_detector/training_data.sha256) from [Hugging Face revision fc7ab757](https://huggingface.co/datasets/ZhiqiEliWang/scambridge-training-data/tree/fc7ab757cee7bbff983b264875b2824e69a038e1) and [419 evaluation inputs](../reproduction_inputs.sha256). The gated archive includes the data-use notice and a reversible patch that restores the original splits, training files, per-model predictions and checksum lists. See the [two evaluation modes](../README.md#reviewer-quick-start) and [data-use terms](../DATA_LICENSES.md). Treat URLs and contact details in messages as untrusted text. Do not attempt to identify study participants.

The study materials document the original procedure. The original web deployment used additional plugins, styles and supporting files. Analyzing the released responses requires no survey server.

## Model inventory

[model-sources.tsv](model-sources.tsv) lists immutable Hugging Face revisions, download links, byte counts and SHA-256 hashes for the following resources.

| Release | Count |
| --- | ---: |
| PsyScam detectors | 5 |
| Two-dataset detectors and Vanilla FT baselines | 18 |
| Three-dataset ScamBridge detectors | 3 |
| Explainer | 1 |
| Ablation and evasion adapters | 10 |
| SVM and RoBERTa baselines | 6 |

The 27 merged checkpoints use the GGUF format with a matching Ollama Modelfile. The training script also defines three Vanilla FT targets trained on all datasets for Qwen3-0.6B, Qwen3-1.7B and DeepSeek-R1-1.5B. Those targets have training recipes only. They are outside the held-out comparisons selected by the Table 2 and Table 3 scripts.

The code is distributed under the [MIT License](../LICENSE). Model weights, datasets and third-party components remain subject to their respective terms. See the [SwipeStats data restrictions](../DATA_LICENSES.md#swipestats-conversation-data) and [dataset and model references](reference.md).
