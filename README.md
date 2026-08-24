# ScamBridge

**Psychological-technique-guided scam detection and explanation with small, locally-deployable LLMs.**

ScamBridge detects scam messages by first making the *persuasion mechanism* explicit. A
large teacher model (`gpt-oss:120b`) is prompted to label which of nine psychological
techniques (PTs) a message uses and to justify its verdict; those reasoning traces are then
distilled into sub-2B student models (Qwen3 0.6B/1.7B, DeepSeek-R1 1.5B, Llama 3.2 1B,
Gemma 3 1B) that run on-device via Ollama. The result is a detector that is both accurate
and able to *explain* its decision in terms a user can act on — which is what the
accompanying user study measures.

This repository contains the full pipeline: dataset construction, teacher inference,
student fine-tuning, detector/explainer evaluation, and the user-study analyses.

**The nine psychological techniques:** Authority and Impersonation, Consistency, Fear and
Intimidation, Liking, Phantom Riches, Pretext and Trust, Reciprocity, Social Proof, Urgency
and Scarcity.

---

## Contents

- [Pipeline overview](#pipeline-overview)
- [Setup](#setup)
- [Data](#data)
- [Models](#models)
- [Reproducing the paper results](#reproducing-the-paper-results)
- [Training from scratch](#training-from-scratch)
- [Repository layout](#repository-layout)
- [Prompts](#prompts)
- [Configuration](#configuration)
- [Known gaps](#known-gaps)
- [License](#license)

---

## Pipeline overview

| Stage | What happens | Code |
| --- | --- | --- |
| 1. Data | Build balanced scam/ham evaluation splits from the source corpora | `data/utils/` |
| 2. Teacher inference | `gpt-oss:120b` labels PTs + produces a reasoning trace for each training message | `train_detector/teacher_inference.py` |
| 3. Distillation | Student models are LoRA fine-tuned on the teacher traces, exported to GGUF, registered in Ollama | `train_detector/fine_tuning_scripts/` |
| 4. Detector eval | Students and baselines are scored on held-in / held-out corpora | `eval_detector/` |
| 5. Explainer eval | Generated explanations are scored for faithfulness and quality | `eval_explainer/` |
| 6. User study | Human accuracy, reaction time, and questionnaire analyses | `user_study/` |

Stages 4–6 depend on the artifacts produced by earlier stages. If you only want to
reproduce the *evaluation* numbers, use the released fine-tuned models (see
[Models](#models)) and start at stage 4.

---

## Setup

### Prerequisites

| Requirement | Needed for | Notes |
| --- | --- | --- |
| [Conda](https://docs.conda.io/en/latest/miniconda.html) / Anaconda | everything | environments are created by `setup.sh` |
| [Ollama](https://ollama.com/) | all detector inference | every `ollama/...` model in the configs is served locally |
| NVIDIA GPU + CUDA | inference, fine-tuning, explainer metrics | the teacher (`gpt-oss:120b`) needs substantial VRAM; the students do not |
| API keys | proprietary-model baselines only (GPT-5.1, Gemini, Claude) | see [API keys](#api-keys) |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | fine-tuning only | not needed to evaluate released models |

### Install

```bash
bash setup.sh
```

This clones [llama.cpp](https://github.com/ggml-org/llama.cpp) (used for GGUF conversion)
and creates two conda environments:

- **`scam`** — the main environment for data prep, inference, training, and evaluation.
- **`explainer_metrics`** — an isolated environment for the explainer metrics, whose
  dependencies conflict with the main environment.

Useful flags: `--recreate-env`, `--skip-metrics-env`, `--skip-llama-cpp`, `--yes`
(non-interactive). Run `bash setup.sh --help` for the full list.

```bash
conda activate scam              # everything except explainer metrics
conda activate explainer_metrics # eval_explainer/run_metrics.py, Phase 2 of run_pipeline.sh
```

### API keys

`llm_query/interfaces.py` imports keys from `config/keys.py`:

```python
# config/keys.py
gemini_key     = "..."
openai_key     = "..."
openrouter_key = "..."
anthropic_key  = "..."
```

This module is imported unconditionally, so the file must exist even for runs that only use
local Ollama models — empty strings are fine in that case.

### LLaMA-Factory (fine-tuning only)

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

### AlignScore (explainer metrics only)

`eval_explainer/run_metrics.py` requires the `AlignScore-large.ckpt` checkpoint from the
[AlignScore](https://github.com/yuh-zha/AlignScore) release. Download it and update
`ckpt_path` in that file to point at your local copy.

---

## Data

`data/` is excluded from version control except for Python files and a few small corpora, so
most datasets must be obtained from their original sources before the loaders will run.

| Dataset | Role | Source | In this repo? |
| --- | --- | --- | --- |
| PsyScam (hybrid) | main in-distribution benchmark, carries ground-truth PT labels | `data/hybrid_data/psyscam_hybrid.jsonl` | yes |
| PsyScam (clean) | PT ground truth used by `pt_correctness` | `data/hybrid_data/clean_psyscam_hybrid.jsonl` | yes |
| SmishTank | real-world smishing, scam-only | `data/real_world_data/smishtank.csv` | yes |
| ePhishLLM (English) | phishing email; held-out arm of the LOO experiment | [arXiv:2509.01791](https://arxiv.org/abs/2509.01791) → `data/llm_data/ephishLLM.json` | no |
| ScamDigger | romance-scam profiles (scam half of the romance split) | [Betawolf/scamdiggerprofiles](https://github.com/Betawolf/scamdiggerprofiles) → `data/real_world_data/scamdigger_scams_messages.csv` | no |
| SwipeStats | benign dating conversations (ham half of the romance split) | [swipestats.io](https://www.swipestats.io/) → `data/real_world_data/swipestats_extracted/` | no |
| SmishX | out-of-distribution smishing benchmark | [yizhu-joy/SmishX](https://github.com/yizhu-joy/SmishX) (`data/dataset.csv`) → `data/real_world_data/smish_x_dataset.csv` | no |

Paths are registered in [`data/__init__.py`](data/__init__.py) and parsed by
[`data/dataset.py`](data/dataset.py). Place each downloaded file at the path its registry
entry names, then build the balanced evaluation splits:

```bash
python -m data.utils.load_and_save_psyscam_hybrid   # -> data/eval_datasets/psyscam_hybrid_1458/
python -m data.utils.load_and_save_ephishllm        # -> data/eval_datasets/ephishllm_english_1000/
python -m data.utils.load_and_save_romance          # -> data/eval_datasets/romance_scams_1000/
```

Each loader writes a 50/50 scam/ham `train.jsonl` + `test.jsonl` pair under
`data/eval_datasets/` with `--seed 42`. `train.jsonl` feeds teacher inference and
fine-tuning; `test.jsonl` feeds evaluation.

User-study data (participant responses, stimuli) is available on request at:

<https://drive.google.com/drive/folders/1u8z3V9TVIfZsksY1VcKL3ZLiFxbK_g-p?usp=sharing>

Unpack it into `user_study/user_study_data/`, which is where the analysis scripts read from.

---

## Models

The fine-tuned detector and explainer models are published here:

<https://hf.co/collections/ZhiqiEliWang/spade>

The evaluation configs address models by their **Ollama tag** (for example
`ollama/qwen3_0.6b_psyscam:latest`, `ollama/qwen3_1.7b_psyscam_romance_ephishllm:latest`).
After downloading a model, register it with Ollama using the tag the config expects:

```bash
ollama create qwen3_0.6b_psyscam -f <path-to-Modelfile>
ollama list   # confirm the tag matches the config
```

Non-fine-tuned baselines are pulled directly, e.g.:

```bash
ollama pull qwen3:0.6b-fp16
ollama pull qwen3:1.7b-fp16
ollama pull deepseek-r1:1.5b-qwen-distill-fp16
ollama pull gemma3:1b-it-fp16
ollama pull llama3.2:1b-instruct-fp16
ollama pull gpt-oss:120b    # teacher
```

---

## Reproducing the paper results

All commands run from the repository root with `conda activate scam` (unless noted).
`eval_detector.performance` is **resumable** — it writes one JSONL per model and skips
completed work, so an interrupted run can be restarted with the same command.

Results are written under `results/`, which is not version-controlled. Analyses in the
second table below **read the JSONL files produced by the first table**, so run the
relevant `performance` config before them.

### Detector evaluation

| Result | Command |
| --- | --- |
| In-distribution performance on PsyScam (ScamBridge vs. zero-shot, Fraud-R1, and proprietary baselines) | `python -m eval_detector.performance --config-name ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml` |
| Leave-one-out generalization (full pipeline: data → teacher → SFT → eval) | `bash main_exp_scripts/loo_eval.sh` |
| LOO evaluation only, per corpus | `python -m eval_detector.performance --config-name loo_performance_psyscam_1458.yaml`<br>`… --config-name loo_performance_ephishllm_1000.yaml`<br>`… --config-name loo_performance_romance_scams_1000.yaml` |
| Out-of-distribution performance on SmishX | `python -m eval_detector.performance --config-name ood_performance_smish_x.yaml` |
| Inference latency | `python -m eval_detector.performance --config-name latency_smish_x.yaml` |

### PT and failure analyses

| Result | Command |
| --- | --- |
| PT-labelling correctness against ground truth | `python -m eval_detector.pt_correctness` |
| Distribution of PT counts per dataset | `python -m eval_detector.dataset_pt_count` |
| Detector performance restricted to low-PT messages | `python -m eval_detector.low_pt_perf` |
| False negatives as a function of PT count (McNemar + difference-in-differences) | `bash main_exp_scripts/low_pt_fn.sh` |
| What the detector reasons about on low-PT misses | `python -m eval_detector.low_pt_reasoning` |
| FP-vs-TP and FN-vs-TN failure characterisation | `python -m eval_detector.failure_case_analysis` |
| "Any PT ⇒ scam" rule-based baseline | `python -m eval_detector.pt_rule_based_classification` |
| Prompt × reasoning 2×2 ablation (GPT-5.1) | `python -m eval_detector.prompt_reasoning_ablation` |

### Explainer evaluation

```bash
bash eval_explainer/run_pipeline.sh
```

Phase 1 generates explanations in the `scam` environment; Phase 2 scores them in
`explainer_metrics`. The script switches environments itself, so run it from a shell where
`conda` is initialised. To run the phases separately:

```bash
conda activate scam
python -m eval_explainer.run_generation --output_dir results/evals/explainer_eval \
  --explainer_model "ollama/qwen3_0.6b_explainer:latest"

conda activate explainer_metrics
python -m eval_explainer.run_metrics --output_dir results/evals/explainer_eval \
  --device cuda --eval_baselines
```

### User study

```bash
python -m user_study.user_study_results     # accuracy, pre/post comparisons, questionnaire
python -m user_study.reaction_time          # reaction-time analyses
python -m user_study.did_trial_level_pt_test  # trial-level difference-in-differences
python -m user_study.performance_characteristics.performance_characteristics_analysis
```

The last script covers performance across participant characteristics (age, education,
baseline proficiency) and writes tables and figures to
`results/performance_characteristics/`. All four require the user-study data unpacked at
`user_study/user_study_data/`.

### Provenance fusion (supplementary)

Analyses combining a traditional provenance/entity layer with the ScamBridge content layer:

```bash
python -m eval_detector.fusion.run_fusion --corpus all   # calibrated late fusion per corpus
python -m eval_detector.fusion.run_spectrum              # PILFER's home domain vs. beyond it
python -m eval_detector.fusion.run_spade_email           # score an email corpus with the detector
```

`run_fusion` builds each corpus from an existing ScamBridge prediction file, so run the
corresponding `eval_detector.performance` config first. `run_spectrum` additionally requires
the Nazario phishing and SpamAssassin email corpora, which are not included here. The
caveats each script reports in its output (notably that the "traditional" arm is not a
faithful PILFER replication) are documented in the module docstrings.

---

## Training from scratch

Full instructions — teacher inference, `dataset_info.json` registration, LoRA fine-tuning,
GGUF export, and Ollama registration — are in **[`train_detector/README.md`](train_detector/README.md)**,
which covers both the distillation workflow and the vanilla (ground-truth-label) ablation.

The explainer is trained separately:

```bash
python -m train_explainer.prepare_data
bash train_explainer/explainer_qwen3_0.6b.sh
```

Note that the LOO scripts hard-code `CUDA_VISIBLE_DEVICES=2,3` and export GGUF files to
`/data/ollama_ft_models/`; adjust both for your machine.

---

## Repository layout

```
scambridge/
├── config/               # Hydra/YAML configs
│   ├── evals/            #   detector evaluation runs
│   ├── llm_query/        #   inference/query tasks
│   ├── keys.py           #   API keys (see Setup)
│   └── viz_config.py     #   shared paper plotting style
├── data/                 # Dataset registry, loaders, and split builders
│   ├── __init__.py       #   DATASETS registry: name -> path
│   ├── dataset.py        #   per-corpus parsing
│   └── utils/            #   split builders (load_and_save_*.py)
├── llm_query/            # Inference layer: LLM interfaces, prompt templates, response parsing
├── train_detector/       # Teacher inference + detector fine-tuning (see its README)
├── train_explainer/      # Explainer data prep and fine-tuning
├── eval_detector/        # Detector metrics, PT analyses, ablations, plots
│   └── fusion/           #   provenance/entity layer + late fusion (supplementary)
├── eval_explainer/       # Explanation generation + faithfulness/quality metrics
├── main_exp_scripts/     # End-to-end paper experiment drivers (LOO, low-PT FN)
├── user_study/           # User-study analyses and study artifacts
├── environment.yml       # Main conda environment (`scam`)
├── environment.explainer_metrics.yml  # Metrics environment (`explainer_metrics`)
└── setup.sh              # Bootstrap script
```

Not version-controlled: `data/` (except Python files and the small corpora listed above),
`results/`, `temp/`, `llama.cpp/`, `llama_factory_saves/`, `wandb/`, `user_study/user_study_data/`.

---

## Prompts

Every prompt used in the paper is defined in code:

| Prompt | Location |
| --- | --- |
| Full ScamBridge detector prompt (PT-based analytical classification) | `get_pt_based_analytical_classification_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) |
| Zero-shot baseline | `get_simple_classification_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) |
| Fraud-R1 baseline (helpful-assistance) | `get_fraud_r1_helpful_assistance_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) |
| Fraud-R1 baseline (role-playing) | `get_fraud_r1_role_playing_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) |
| Scam→ham legitimization (balancing synthetic datasets) | `apply_scam_to_ham_template` in [`llm_query/templates.py`](llm_query/templates.py) |

Configs select a prompt by the `template_name` field, resolved through `get_template()`.

---

## Configuration

Experiments are configured with [Hydra](https://hydra.cc/). Each entry point declares its
config directory:

| Entry point | Config directory | Default config |
| --- | --- | --- |
| `eval_detector.performance` | `config/evals/` | pass `--config-name` explicitly |
| `eval_detector.pt_correctness` | `config/evals/` | `pt_correctness.yaml` |
| `eval_detector.prompt_reasoning_ablation` | `config/evals/` | `prompt_reasoning_ablation.yaml` |
| `llm_query.llm_query_main` | `config/llm_query/` | `base.yaml` |

An evaluation config specifies the dataset, output directory, and a list of models. Each
model entry pins four things:

```yaml
- name: "student-after-fine-tuning-ID (qwen3:1.7b)"   # display name used in results and plots
  llm: "ollama/qwen3_1.7b_psyscam:latest"             # backend + model tag
  generation_schema: "scam_classification_reasoning_qwen3"  # decoding + output schema
  template_name: "pt_based_analytical_classification_prompt" # prompt
  template_params: {}
  cache_system_prompt: True
```

Any field can also be overridden on the command line, e.g. `test=true` to run on a small
subset first.

---

## Known gaps

Issues in the current checkout that affect a clean reproduction:

- **The prompt × reasoning ablation reads pre-computed predictions, not the current eval
  configs.** `config/evals/prompt_reasoning_ablation.yaml` points at
  `results/evals/fine_tune_vs_non_finetune_{psyscam_test,ephishllm_english_1000,romance_scams}/`,
  which were produced by an earlier generation of eval configs that no longer ship. The
  ablation reproduces exactly from those four `gpt-5.1-*.jsonl` files per corpus; without
  them, the ephishllm and romance arms can be regenerated from the `ephishllm_english` and
  `romance_scams` datasets, but the psyscam arm additionally needs the 229-id subset file
  `data/fine_tuning_data/psyscam_gpt_oss_120b_test/ids.json`.
- **`train_detector/fine_tuning_scripts/vanilla_sft_v1_mixture/` is not present**, so the
  vanilla fine-tuning ablation described in `train_detector/README.md` cannot be run as
  written.
- **Results are not shipped.** `results/` is git-ignored, so every analysis script that
  reads model output JSONLs requires the corresponding `eval_detector.performance` run
  first.

---

## License

MIT License

Copyright (c) 2026 ScamBridge contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
