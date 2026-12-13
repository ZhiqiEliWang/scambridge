# ScamBridge technical reference

Run commands from the repository root after [setup](../README.md#reviewer-quick-start).

## Dataset sources

The artifact includes the evaluation splits. Only download the upstream files if you want to rebuild them.

| Dataset | Role | Source |
| --- | --- | --- |
| PsyScam (hybrid) | main in-distribution benchmark, carries ground-truth PT labels | `data/hybrid_data/psyscam_hybrid.jsonl` |
| ePhishLLM (English) | held-out phishing email in the leave-one-out experiment | [arXiv:2509.01791](https://arxiv.org/abs/2509.01791) → `data/llm_data/ephishLLM.json` |
| Romance | Two-class benchmark in full mode only | [Apply the gated patch](../README.md#reviewer-quick-start) for the original splits and predictions |
| SmishX | out-of-distribution smishing benchmark | [yizhu-joy/SmishX](https://github.com/yizhu-joy/SmishX) (`data/dataset.csv`) → `data/real_world_data/smish_x_dataset.csv` |

The [dataset registry](../data/__init__.py) defines the expected file locations and the
[parsers](../data/dataset.py) read them. Place each source file at the path in the table.
These commands write to a separate directory to preserve the released inputs and their checksums.

```bash
python -m data.utils.load_and_save_psyscam_hybrid --output_dir outputs/splits/psyscam_hybrid_1458
python -m data.utils.load_and_save_ephishllm --output_dir outputs/splits/ephishllm_english_1000
```

The loaders use seed 42 and split the examples equally between `train.jsonl` and `test.jsonl`.
Class counts vary slightly by split. The training split feeds teacher inference and fine-tuning.
The 1,200-message SmishX test split is already frozen in `data/eval_datasets/smishx_1200/` with
the message order, IDs and binary labels used for accuracy and latency.

## Saved predictions

Table 2 reads one JSONL file per model under `results/evals/loo/performance_romance_scams_1000/` and `results/non_llm_ood/`, just as it does for the other datasets. To compute statistics directly after applying the patch, run the following example.

```bash
.venv/bin/python - <<'PYTHON'
from eval_detector.model_outputs import labels, read_jsonl
from eval_detector.performance import compute_metrics

rows = read_jsonl("results/evals/loo/performance_romance_scams_1000/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl")
truth, predicted = labels(rows)
print(len(rows), compute_metrics(predicted, truth))
PYTHON
```

## Model locations

The fine-tuned students and non-LLM baselines tested on PsyScam or EPhishLLM in Table 2 trained on Romance and the other dataset. The held-out ablation and the newer-generation evasion experiment used PsyScam and Romance. The detectors used for email and SmishX trained on all three datasets. Public runs evaluate these checkpoints without retraining them.

The inference scripts download the required checkpoints from Hugging Face. The [model inventory](model-sources.tsv) gives revision-specific URLs, sizes and SHA-256 checksums.

| Asset | Location |
| --- | --- |
| Merged detector weights and GGUF files | `ZhiqiEliWang/<model tag>` in the [model registry](../llm_query/model_registry.py) |
| SVM and RoBERTa | [scambridge-non-llm-baselines](https://huggingface.co/ZhiqiEliWang/scambridge-non-llm-baselines) |
| Ablation and evasion adapters | [scambridge-ablation-adapters](https://huggingface.co/ZhiqiEliWang/scambridge-ablation-adapters) |

## Saved measurements

Figure 6 uses the PT-guided teacher run from Table 14. The teacher row in Table 1 uses the plain prompt. For the two email scoring runs, see the [PILFER protocol](../eval_detector/fusion/PILFER.md).

The Table 16 script averages all 1,200 recorded latencies per model. The released means for Qwen3-1.7B and DeepSeek-R1-1.5B are 2.89 s and 3.70 s. The paper reports 2.83 s and 2.86 s. The 0.6B latency (2.28 s) and the three accuracy values match Table 16.

## Runtime settings

Pass one or more options to `bash setup.sh` to install additional environments.
Run `bash setup.sh --help` for details. The environments live under the checkout. By default,
uv stores its managed Python versions and cache under your home directory.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODELS_DIR` | `models/` | Downloaded checkpoints |
| `WORKERS` | `8` | Concurrent requests in typical inference runs |
| `OLLAMA_PORT` | `11435` | Local Ollama server port |
| `VLLM_SERVER_PORT` | `8000` | Local vLLM server port |
| `GPU_MEM_UTIL` | `0.85` | Fraction of GPU memory allocated to vLLM |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | `1` unless set | Limit CPU thread pools on shared servers |

This example limits vLLM to 25% of the GPU memory for a smoke test.

```bash
GPU_MEM_UTIL=0.25 bash main_exp_scripts/smoke_test.sh --backend vllm --gpu 0 --out outputs/vllm_shared
```

## Explainer metrics

The [explainer setup](../README.md#explainer-evaluation-table-8) creates `.venv-explainer-metrics` with Python 3.11.
Set `METRICS_PYTHON` to use another compatible interpreter or `ALIGNSCORE_CKPT` to use a local copy of the
[AlignScore-large checkpoint](https://huggingface.co/yzha/AlignScore/blob/main/AlignScore-large.ckpt).

The paper used PyTorch 2.8.0, while AlignScore's package metadata requires a version below 2.
[Setup](../setup.sh) installs a fixed AlignScore revision and pins its [dependencies](../requirements-explainer-metrics.txt)
separately. The [compatibility helper](../eval_explainer/metric_compat.py) supplies the AdamW import that
AlignScore expects. Scoring does not use the optimizer. The [original environment](../environment.explainer_metrics.yml)
is available for reference.

## Configuration

The evaluation modules use [Hydra](https://hydra.cc/) to read the following configurations.

| Entry point | Config directory | Default config |
| --- | --- | --- |
| `eval_detector.performance` | `config/evals/` | pass `--config-name` explicitly |
| `eval_detector.pt_correctness` | `config/evals/` | `pt_correctness.yaml` |
| `eval_detector.non_llm_methods` | `config/non_llm_baseline/` | `base.yaml` (one config per SVM/RoBERTa run in Table 2) |

An evaluation config specifies the dataset, output directory and models. This example defines a detector.

```yaml
- name: "student-after-fine-tuning-ID (qwen3:1.7b)"   # display name used in results and plots
  llm: "ollama/qwen3_1.7b_psyscam:latest"             # backend + model tag
  generation_schema: "scam_classification_reasoning_qwen3"  # decoding + output schema
  template_name: "pt_based_analytical_classification_prompt" # prompt
  template_params: {}
  cache_system_prompt: True
```

For direct Hydra invocations, `test=true` selects a small subset. The reproduction scripts accept `--limit N` for inference checks.
