# PT Based Scam Detection and Explaination

NOTE: This version should be the internal version for the project. The internal version should have every script for this project (including finetuning, data preparation, etc.). The camera ready version should be the version that is used for replicating the results in the paper. The camera ready version should be using our fine-tuned models instead of having to train them from scratch.

An LLM-based system for detecting and explaining psychological techniques (PTs) in scam messages using various language models and fine-tuning techniques.

## Setup

### Prerequisites
- [Conda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/)
- Git

### Installation

Run the setup script to clone dependencies and create the conda environment:

```bash
./setup.sh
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

```
scam-detect/
├── llm_query/              # LLM querying backbone for scam classification
├── data/                   # Datasets (BBB, real-world scam data, etc.)
├── llama_factory_scripts/  # Fine-tuning and distillation scripts
├── config/                 # Configuration files for different tasks
├── results/                # Output results from LLM queries
├── notebooks/              # Jupyter notebooks for analysis
└── visualization/          # HTML visualization tools
```

## Usage

### LLM Query Tasks

Run scam classification tasks using Hydra configuration:

```bash
python llm_query/llm_query_main.py --config-name=<config_name>
```

Example configurations:
- `llm_scam_classification.yaml` - Basic scam classification
- `llm_scam_classification_psy_scam_v3_prompt.yaml` - Psychological scam detection
- `bbb_cleaning.yaml` - BBB data cleaning


### Fine-tuning

Prepare distillation datasets and run fine-tuning scripts in `llama_factory_scripts/`.

## Configuration

All task configurations are stored in `config/llm_query/`. Edit the YAML files to customize:
- Model selection
- Prompt templates
- Data sources
- Output paths

## License

[Add your license here]

