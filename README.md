# PT Based Scam Detection and Explanation

NOTE: This version should be the internal version for the project. The internal version should have every script for this project (including finetuning, data preparation, etc.). The camera ready version should be the version that is used for replicating the results in the paper. The camera ready version should be using our fine-tuned models instead of having to train them from scratch.

An LLM-based system for detecting and explaining psychological techniques (PTs) in scam messages using various language models and fine-tuning techniques.

## Setup

### Prerequisites
- [Conda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/)
- Git

### Installation

Run the setup script to clone dependencies and create conda environments:

```bash
bash setup.sh
```

This will:
1. Clone the [llama.cpp](https://github.com/ggml-org/llama.cpp) repository
2. Create a conda environment named `scam` from `environment.yml`
3. Create a conda environment named `explainer_metrics` from `environment.explainer_metrics.yml`

Optional flags:
- `--recreate-env` recreates existing conda environments
- `--skip-metrics-env` skips the `explainer_metrics` environment

### Activate Environments

```bash
conda activate scam
```

For explainer metrics (used by `eval_explainer/run_metrics.py` and Phase 2 of `eval_explainer/run_pipeline.sh`):

```bash
conda activate explainer_metrics
```

`eval_explainer/run_metrics.py` expects an AlignScore checkpoint (`AlignScore-large.ckpt`). Download it from the AlignScore release and update `ckpt_path` in `eval_explainer/run_metrics.py` for your local path.

### Install LLaMA-Factory

For fine-tuning capabilities, you'll need to install [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Follow the installation instructions at:

**https://github.com/hiyouga/LLaMA-Factory#installation**

Recommended installation method:

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

## Project Structure

This repository is organized by pipeline stage: data prep, querying/generation, training, and evaluation.

```
spade/
├── config/               # Hydra/YAML configs for querying, training, and evaluation
├── data/                 # Dataset loaders and dataset conversion/cleanup utilities
├── llm_query/            # Main inference/query pipeline, prompt templates, and response handlers
├── train_detector/       # Detector distillation/teacher inference + fine-tuning scripts
├── train_explainer/      # Explainer data prep and fine-tuning scripts
├── eval_detector/        # Detector metrics, plots, and ablation/performance evaluation scripts
├── eval_explainer/       # Explainer generation + metric/evaluation pipeline
├── main_exp_scripts/     # Paper-oriented experiment driver scripts (e.g., LOO pipeline)
├── user_study/           # User-study scripts and study artifacts
├── temp/                 # Temporary intermediate outputs (JSONL artifacts)
├── environment.yml       # Main conda environment definition (`scam`)
├── environment.explainer_metrics.yml  # Reproducible metrics environment (`explainer_metrics`)
└── setup.sh              # Environment/bootstrap setup script
```

## Models and Data

Models used in the experiments are in this Hugging Face collection:

https://hf.co/collections/ZhiqiEliWang/spade

To port a model to Ollama, download the model files and run:

```bash
sh load_model.sh
```

User study data is available at:

https://drive.google.com/drive/folders/1u8z3V9TVIfZsksY1VcKL3ZLiFxbK_g-p?usp=sharing

Access to this drive will be granted upon request.

## Usage
To reproduce key results from the paper, use the following entry points:

### Main Experiments: PsyScam Evaluation
Evaluate configured models on the PsyScam benchmark:
```bash
python -m eval_detector.performance --config-name ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml
```

### Leave-One-Out Evaluation

```bash
bash main_exp_scripts/loo_eval.sh
```

### PT Correctness:

```bash
python -m eval_detector.pt_correctness
```

### User Study

Accuracy, reaction-time, and questionnaire analyses:
```bash
python -m user_study.user_study_results
python -m user_study.reaction_time
```

Performance across participant characteristics (age, education, baseline proficiency):
```bash
python -m user_study.performance_characteristics.performance_characteristics_analysis
```
See `user_study/performance_characteristics/README.md` for the plot-only path and
the secondary re-analyses.

### Fine-tuning

Prepare distillation datasets and run fine-tuning scripts in `train_detector/fine_tuning_scripts/` and `train_explainer/`.

## Configuration

Configuration files are organized under `config/`:
- `config/llm_query/` for inference/query tasks
- `config/evals/` for evaluation runs

Edit YAML files to customize:
- Model selection
- Prompt templates
- Data sources
- Output paths

## Prompts

Here's the list of prompts, and where they live in the repository:

- Fraud-R1 Prompt: [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) defines `get_fraud_r1_helpful_assistance_prompt`, the one used in all Fraud-R1 experiments.
- Full SPADE detector prompt: [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) defines `get_pt_based_analytical_classification_prompt`.
- Zero-shot Prompt: [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py) defines `get_simple_classification_prompt`.
- Scam Legitimization for Balanced Datasets: [`llm_query/templates.py`](llm_query/templates.py) defines `apply_scam_to_ham_template`.

## License

MIT License

Copyright (c) 2026 SPADE contributors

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
