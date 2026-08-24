# PT Based Scam Detection and Explanation

NOTE: This version should be the internal version for the project. The internal version should have every script for this project (including finetuning, data preparation, etc.). The camera ready version should be the version that is used for replicating the results in the paper. The camera ready version should be using our fine-tuned models instead of having to train them from scratch.

An LLM-based system for detecting and explaining psychological techniques (PTs) in scam messages using various language models and fine-tuning techniques.

## Setup

### Prerequisites
- [Conda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/)
- Git

### Installation

Run the setup script to clone dependencies and create the conda environment:

```bash
bash setup.sh
```

This will:
1. Clone the [llama.cpp](https://github.com/ggml-org/llama.cpp) repository
2. Create a conda environment named `scam` from `environment.yml`

### Activate Environment

```bash
conda activate scam
```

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
├── config/               # Hydra/YAML configs for querying, training, evals, and baselines
├── data/                 # Dataset loaders and dataset conversion/cleanup utilities
├── llm_query/            # Main inference/query pipeline, prompt templates, and response handlers
├── train_detector/       # Detector distillation/teacher inference + fine-tuning scripts
├── train_explainer/      # Explainer data prep and fine-tuning scripts
├── eval_detector/        # Detector metrics, plots, and ablation/performance evaluation scripts
├── eval_explainer/       # Explainer generation + metric/evaluation pipeline
├── main_exp_scripts/     # Paper-oriented experiment driver scripts (e.g., LOO pipeline)
├── exp_utility_scripts/  # One-off experiment helper scripts
├── user_study/           # User-study scripts and study artifacts
├── temp/                 # Temporary intermediate outputs (JSONL artifacts)
├── environment.yml       # Conda environment definition
└── setup.sh              # Environment/bootstrap setup script
```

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
- `config/non_llm_baseline/` for traditional baseline methods

Edit YAML files to customize:
- Model selection
- Prompt templates
- Data sources
- Output paths

## License

[Add your license here]
