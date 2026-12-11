# ScamBridge

Scam content changes from one domain to the next, but the Psychological Techniques (PTs) it relies on, such as
urgency and authority, recur across domains and explain how a message manipulates its recipient. ScamBridge
represents a message by the PTs it deploys, each with its evidence span and intended effect, and uses this one
structure to ground both model detection and explanations for users.

- **Detection.** Small language models (0.6B to 1.7B parameters) learn from PT-structured reasoning traces of a
  teacher (`gpt-oss-120b`), which improves out-of-distribution F1 by 19.9 percentage points over vanilla fine-tuning.
  They are 120 times smaller and 26 times faster than prior LLM-based scam detectors.
- **Explanation.** In a between-subjects user study (196 participants, 5,096 trials), participants who received PT
  explanations improved their later unaided detection accuracy from 0.794 to 0.842 (p = .020).

This repository contains the code, data and model outputs behind every result in the paper (USENIX Security '27),
and one script per result to reproduce it.

**The nine psychological techniques:** Authority and Impersonation, Consistency, Fear and
Intimidation, Liking, Phantom Riches, Pretext and Trust, Reciprocity, Social Proof, Urgency
and Scarcity.

---

## Contents

- [Pipeline overview](#pipeline-overview)
- [Setup](#setup)
- [Data](#data)
- [Reproducing the paper results](#reproducing-the-paper-results)
- [Training from scratch](#training-from-scratch)
- [Repository layout](#repository-layout)
- [Prompts](#prompts)
- [Configuration](#configuration)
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

Stages 4–6 depend on the artifacts produced by earlier stages. The released checkpoints and the model outputs in
`results/` let you start at stage 4; see [Reproducing the paper results](#reproducing-the-paper-results).

---

## Setup

### Prerequisites

| Requirement | Needed for | Notes |
| --- | --- | --- |
| Linux x86_64, `bash`, `curl`, `git`, `tar`, `zstd` | everything | tested on Ubuntu 24.04 |
| [uv](https://docs.astral.sh/uv/) | everything | `setup.sh` installs it into `~/.local/bin` if missing |
| NVIDIA GPU | running the models | 8 GB for the small models, 20 GB for the email experiment (Table 10), ~65 GB for the teacher (`gpt-oss:120b`) |
| API keys | commercial-model baselines only (GPT-5.1, Gemini, Claude) | see [API keys](#api-keys) |

### Install

```bash
bash setup.sh                    # .venv: data, evaluation, analyses, user study (~2 min, ~1.5 GB)
source .venv/bin/activate
bash data/download_training_data.sh   # training data from Hugging Face into data/fine_tuning_data/ (~10 s, 25 MB)
```

To run the models, add an inference server (both load the same Hugging Face checkpoints, chat templates and
sampling settings):

```bash
bash setup.sh --ollama           # Ollama 0.17.6, the version the paper used, in .tools/ (~1 min, ~4 GB)
bash setup.sh --vllm             # vLLM 0.28.0 in .venv-vllm (~5 min, ~8 GB)
bash setup.sh --baselines        # torch/transformers in .venv: SVM/RoBERTa baselines, explainer (~3 min, ~6 GB)
```

`bash setup.sh --train` builds the fine-tuning environment ([Training from scratch](#training-from-scratch)) and
`bash setup.sh --explainer-metrics` the conda environment for the explainer metrics, whose dependencies conflict
with `.venv`. Every package is pinned in `requirements*.txt`; nothing is installed outside the repository except uv,
its cache, and the NLTK data of the SVM baseline (`~/nltk_data`).

### API keys

Commercial models read their keys from `OPENAI_API_KEY`, `GEMINI_API_KEY` and `ANTHROPIC_API_KEY`, or else from
`config/keys.py`. Local Ollama and vLLM runs need no keys.

### AlignScore (explainer metrics only)

`eval_explainer/run_metrics.py` requires the `AlignScore-large.ckpt` checkpoint from the
[AlignScore](https://github.com/yuh-zha/AlignScore) release. Download it and update
`ckpt_path` in that file to point at your local copy.

---

## Data

The evaluation splits (`data/eval_datasets/`), the PsyScam PT labels (`data/hybrid_data/`) and the model outputs
behind every table and figure (`results/`) are in this repository. The training data (the teacher's reasoning
traces, the Vanilla FT and explainer data) are on Hugging Face
([`ZhiqiEliWang/scambridge-training-data`](https://huggingface.co/datasets/ZhiqiEliWang/scambridge-training-data))
and are downloaded by `bash data/download_training_data.sh`. The fine-tuned detectors are on Hugging Face as
`ZhiqiEliWang/<model tag>` (merged checkpoint and `gguf/`), and the SVM/RoBERTa baselines as
`ZhiqiEliWang/scambridge-non-llm-baselines`, and the LoRA adapters of the ablation and evasion experiments as
`ZhiqiEliWang/scambridge-ablation-adapters`; the scripts download what they need.

To rebuild the evaluation splits from the original sources:

| Dataset | Role | Source |
| --- | --- | --- |
| PsyScam (hybrid) | main in-distribution benchmark, carries ground-truth PT labels | `data/hybrid_data/psyscam_hybrid.jsonl` |
| ePhishLLM (English) | phishing email; held-out arm of the LOO experiment | [arXiv:2509.01791](https://arxiv.org/abs/2509.01791) → `data/llm_data/ephishLLM.json` |
| Romance scams | romance fraud; ScamDigger profiles as the scam half combined with SwipeStats dating conversations as the ham half | [Betawolf/scamdiggerprofiles](https://github.com/Betawolf/scamdiggerprofiles) + [swipestats.io](https://www.swipestats.io/) → `data/real_world_data/romance_scams.jsonl` |
| SmishX | out-of-distribution smishing benchmark | [yizhu-joy/SmishX](https://github.com/yizhu-joy/SmishX) (`data/dataset.csv`) → `data/real_world_data/smish_x_dataset.csv` |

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

The user-study responses are in `user_study/user_study_data_hashed/` (Prolific IDs replaced by
keyed hashes), and the jsPsych task is in `user_study/user_study_materials/`.

---

## Reproducing the paper results

One script per result, run from the repository root:

| Result | Command | Time |
| --- | --- | --- |
| Figure 2, Figure 10: PTs per message and per PT | `bash main_exp_scripts/fig2_pt_distribution.sh` | 5 s |
| Table 1, Table 14: detection on PsyScam, false positives by message type and of the Any-PT heuristic | `bash main_exp_scripts/table1_detection.sh` | 10 s; rerun ~6 h (vLLM ~2.5 h) |
| Figure 3: commercial models with the plain vs the PT-guided prompt, with paired bootstrap tests | `bash main_exp_scripts/fig3_commercial_pt_prompt.sh` | 10 s; rerun 10-20 h, ~US$30-60 of API calls |
| Figure 5: PT identification | `bash main_exp_scripts/fig5_pt_reasoning.sh` | 15 s; rerun ~7 h |
| Table 2: leave-one-dataset-out generalization | `bash main_exp_scripts/table2_ood_loo.sh` | 5 s; rerun ~7 h |
| Table 3: precision and recall out of distribution | `bash main_exp_scripts/table3_ood_failure_modes.sh` | 5 s; rerun ~1.5 h |
| Table 10, Tables 17-19: ScamBridge with PILFER and with Phishpedia on email | `bash main_exp_scripts/table10_pilfer_fusion.sh` | 40 s; rerun ~8.5 h |
| Table 11: ablation of the distillation components (and the in-domain ablation) | `bash main_exp_scripts/distillation_ablation.sh` | 5 s; rerun ~25 min (vLLM) |
| Table 12: F1 under evasion attacks | `bash main_exp_scripts/evasion_attacks.sh` | 5 s; rerun ~30 min (vLLM) |
| Table 15: on-device deployment | `bash main_exp_scripts/on_device_deployment.sh` | 1 s |
| User study: Tables 4-7, 20, 21, Figures 8, 9, 11 and the numbers in the text | `bash main_exp_scripts/user_study.sh` | 15 s |
| All of the above | `bash main_exp_scripts/all_results.sh` | ~2 min |

Each script prints its tables and writes its figures to `outputs/<script>/`, and keeps a log in
`outputs/logs/<script>.log`. By default it computes the result from the model outputs in `results/`, on CPU.
With `--mode rerun` it first regenerates those outputs with the released checkpoints into `outputs/runs/`, then
computes the same result from them; a `src` column shows which outputs each row used. The rerun times above are
for one RTX PRO 6000 with Ollama and 8 concurrent requests (Table 1 measured, the others estimated); vLLM is about
2.5 times faster. A rerun resumes where it stopped.

```
bash main_exp_scripts/<script>.sh [--mode saved|rerun] [--backend ollama|vllm] [--gpu ID] [--limit N] [--out DIR]
```

- `--backend`: `ollama` (default, as in the paper) or `vllm`.
- `--limit N`: only the first N test messages, e.g. `--limit 50` to check a rerun in minutes.
- `--gpu ID`: GPU for the inference server (default 0).
- `WITH_TEACHER=1`: also rerun the teacher `gpt-oss:120b` (~65 GB of GPU memory); otherwise its rows use
  `results/`. `WITH_API=1`: also re-query the commercial models.
- `WORKERS` (concurrent requests, default 8), `GPU_MEM_UTIL` (vLLM, default 0.85), `OLLAMA_PORT` (default 11435;
  the scripts start their own Ollama server and stop it on exit), `VLLM_SERVER_PORT` (default 8000), `MODELS_DIR`
  (downloaded checkpoints, default `models/`).

`bash main_exp_scripts/smoke_test.sh` runs the whole rerun path on four messages in about three minutes on CPU: it
downloads one released checkpoint (ScamBridge Qwen3-0.6B, 1.2 GB), serves it with Ollama (or `--backend vllm
--gpu 0`), classifies the messages and recomputes Table 1 with them.

Notes:

- **Commercial models** (Table 1, Figure 3) were queried from December 2025 to January 2026; a rerun queries the
  current model versions.
- **Gemma3 on Ollama.** The Ollama registry no longer serves `gemma3:1b-it-fp16` to Ollama 0.17.6, so the Gemma3
  zero-shot and Fraud-R1 rows of a Table 1 rerun need `--backend vllm`.
- **Ablation and evasion attacks.** These evaluate LoRA adapters on a Qwen3 base model, which only the vLLM
  backend serves, so their reruns default to `--backend vllm`. `distillation_ablation.sh --retrain` also retrains
  the adapters in `.venv-train` (about 10 min each); `evasion_attacks.sh --regenerate-attacks` regenerates the
  attacks with Qwen3.6-27B and judges them with `gpt-oss-120b` (~2-3 h, ~70 GB of GPU memory). `--dry-run` prints
  these steps without running them.
- **On-device deployment.** The phone measurements in `on_device/runs/` need the iPhones to rerun (see
  [`on_device/PLAN.md`](on_device/PLAN.md)); the script recomputes the table from them.
- **Table 2 baselines.** A rerun downloads and tests the released SVM and RoBERTa models (`bash setup.sh
  --baselines`); with `--retrain` it trains them from scratch.

### Other experiments

| Result | Command |
| --- | --- |
| Out-of-distribution performance on SmishX | `python -m eval_detector.performance --config-name ood_performance_smish_x.yaml` |
| Inference latency | `python -m eval_detector.performance --config-name latency_smish_x.yaml` |
| Leave-one-out pipeline end to end (data → teacher → SFT → eval) | `bash main_exp_scripts/loo_eval.sh` |
| Detector performance restricted to low-PT messages | `python -m eval_detector.low_pt_perf` |
| False negatives as a function of PT count (McNemar + difference-in-differences) | `bash main_exp_scripts/low_pt_fn.sh` |
| FP-vs-TP and FN-vs-TN failure characterisation | `python -m eval_detector.failure_case_analysis` |
| "Any PT ⇒ scam" rule-based baseline | `python -m eval_detector.pt_rule_based_classification` |
| Prompt × reasoning 2×2 ablation (GPT-5.1) | `python -m eval_detector.prompt_reasoning_ablation` |

`eval_detector.performance` runs any config in `config/evals/` and is resumable: it writes one JSONL per model and
skips completed work.

### Explainer evaluation

```bash
bash eval_explainer/run_pipeline.sh
```

Phase 1 generates explanations with `.venv`; Phase 2 scores them in the conda environment
`explainer_metrics` (`bash setup.sh --explainer-metrics`), which the script activates itself. To run the phases
separately:

```bash
.venv/bin/python -m eval_explainer.run_generation --output_dir results/evals/explainer_eval \
  --explainer_model "ollama/qwen3_0.6b_explainer:latest"

conda activate explainer_metrics
python -m eval_explainer.run_metrics --output_dir results/evals/explainer_eval \
  --device cuda --eval_baselines
```

### User study analyses

`main_exp_scripts/user_study.sh` runs `python -m user_study.analysis`, which computes
every user-study result in the paper from `user_study/user_study_data_hashed/`; the study task
itself is in `user_study/user_study_materials/`.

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

#### PILFER composition protocol (Table 10)

The paper (Section 4.4.2) points here for the full protocol behind Table 10 and the Phishpedia composition in Appendix H.

**PILFER implementation.** PILFER (Fette et al., 2007) is a random forest over ten features drawn from an email's links and markup. We implement eight of them:

1. IP-based URLs
2. non-matching URLs, whose anchor text names one registrable domain while the `href` targets another
3. "here"-style links
4. HTML email
5. number of links
6. number of distinct registrable domains
7. maximum dots in a link host
8. presence of JavaScript

Links come from both `href` attributes and bare URLs, with domains reduced to registrable form using the public suffix list. As in the original design, the random forest has 300 trees and minimum leaf size 2.

**Omitted features.** The remaining two are the age of linked-to domains and the SpamAssassin score. Both depend on WHOIS lookups and rules from collection time, and querying WHOIS today largely identifies which corpus a message came from. Both omissions weaken PILFER, not ScamBridge, so the fusion gain in Table 10 is an upper bound.

**Corpus.** Following PILFER's evaluation setting:

- Phishing messages come from the Nazario corpus (`phishing0`–`phishing2`, matching the era of the ham).
- Legitimate messages come from the SpamAssassin public corpus (`easy_ham`, `easy_ham_2`, and `hard_ham`).

PILFER's features are extracted from the full message, while ScamBridge receives the subject line plus the de-tagged body, truncated to 6,000 characters. After dropping messages that fail to parse or have an empty body, 6,353 of 6,421 messages remain: 2,241 phishing, 3,868 `easy_ham`, and 244 `hard_ham`. We keep `hard_ham` as a separate stratum of legitimate commercial mail resembling phishing (67% HTML, 52 links per message).

**Campaign-aware splitting.** Phishing corpora are dominated by campaigns: 48.5% of Nazario messages share a normalized 400-character prefix with another message, in clusters of up to 35 near-identical copies. To keep near-duplicates out of both training and test sets, we cluster messages by this prefix and use group-aware stratified 5-fold cross-validation.

**Content score and fusion.** ScamBridge emits a hard label and nine binary PT indicators. Fusion needs a continuous score, so a logistic regression over these ten values gives a calibrated content probability p̃_C. The head reads ScamBridge's output without modifying the model, and the raw label in Table 10 is what ScamBridge produces at deployment. With only ten binary inputs, the head takes few distinct values and cannot resolve a 1%-FPR operating point. Its recall at 1% FPR is therefore near zero despite an F1 of .878; under fusion, PILFER supplies this resolution.

Both arms are isotonically calibrated and combined in logit space:

    p_F = σ(β_0 + β_C · logit(p̃_C) + β_T · logit(p̃_T)),

where p̃_T is PILFER's calibrated probability, with non-negative weights on the two scores. The same protocol fuses the Phishpedia-based checker (Appendix H, Table 18).

Out-of-fold scores come from the group-aware split above. The calibrators and fusion coefficients are fit inside a second, decorrelated group-aware partition, so no parameter is fit on scores from a model that had seen the scored message.

The content arm is the Qwen3-1.7B student trained on PsyScam, Romance, and EPhishLLM; no email from this corpus is in its training data.

---

## Training from scratch

The scripts above use the released checkpoints. To retrain them with the paper's hyperparameters, package versions
(LLaMA-Factory 9fd4b09 with a text-only Gemma3 patch, torch 2.9.1, transformers 4.57.1) and base-model revisions:

```bash
bash setup.sh --train                                            # .venv-train (~5 min, ~6 GB)
bash train_detector/train_detectors.sh list                      # every model, with its recipe and training time
bash train_detector/train_detectors.sh --gpus 0 qwen3_0.6b_psyscam   # one model, ~5 min on one 96 GB GPU
bash train_detector/train_detectors.sh --gpus 0,1 all            # all 30 models, ~2.2 h on two GPUs, ~160 GB
```

A retrained model is exported to `models/retrained/<tag>/` in the layout of the Hugging Face release, and the
`--mode rerun` of the scripts above then evaluates it instead of the release. GPU training is not bitwise
deterministic, so expect F1 within about ±.03 of the released model. Gemma3 and Llama3.2 are gated on Hugging
Face: accept their licenses and set `HF_TOKEN`.

The training steps themselves — teacher inference, `dataset_info.json` registration, LoRA fine-tuning, GGUF
export, and Ollama registration — are described in **[`train_detector/README.md`](train_detector/README.md)**,
which covers both the distillation workflow and the vanilla (ground-truth-label) ablation.

The explainer is trained separately:

```bash
python -m train_explainer.prepare_data
bash train_explainer/explainer_qwen3_0.6b.sh
```

Note that the LOO scripts in `train_detector/fine_tuning_scripts/` hard-code `CUDA_VISIBLE_DEVICES=2,3` and export
GGUF files to `/data/ollama_ft_models/`; adjust both for your machine.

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
├── llm_query/            # Inference layer: LLM interfaces (Ollama, vLLM, APIs), prompts, model registry
├── train_detector/       # Teacher inference + detector fine-tuning (see its README)
├── train_explainer/      # Explainer data prep and fine-tuning
├── eval_detector/        # Detector metrics, PT analyses, ablations, plots
│   ├── ablation/         #   distillation ablation (held_out/, in_domain/)
│   ├── adversarial/      #   evasion attacks
│   ├── false_positives/  #   false positives by message type (Table 14)
│   └── fusion/           #   PILFER and Phishpedia fusion on email
├── eval_explainer/       # Explanation generation + faithfulness/quality metrics
├── on_device/            # iPhone deployment: export, iOS app, measured runs, table
├── main_exp_scripts/     # One script per paper result, plus end-to-end drivers (LOO, low-PT FN)
│   └── lib/              #   shared options, Ollama/vLLM serving
├── results/              # Model outputs behind every table and figure
├── user_study/           # User-study analyses, hashed responses, the jsPsych task
├── requirements*.txt     # Pinned Python packages (.venv, .venv-vllm, baselines, .venv-train)
├── environment.explainer_metrics.yml  # Metrics environment (`explainer_metrics`)
└── setup.sh              # Environment setup
```

Generated and not version-controlled: `outputs/` (script outputs), `models/` (downloaded and retrained
checkpoints), `data/fine_tuning_data/` (downloaded), `.venv*`, `.tools/`, `llama.cpp/`, `llama_factory_saves/`,
`wandb/`.

---

## Prompts

[`PROMPTS.md`](PROMPTS.md) gives the full text of every prompt used in the paper, with a link to where each is defined in the code. The main detection and dataset prompts:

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
| `eval_detector.non_llm_methods` | `config/non_llm_baseline/` | `base.yaml` (one config per SVM/RoBERTa run in Table 2) |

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

## License

Released under the MIT License. See [LICENSE](LICENSE).
