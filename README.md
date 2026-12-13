# ScamBridge

ScamBridge detects scams and explains how messages try to influence their recipients. It identifies psychological techniques (PTs) such as urgency and authority, highlights the relevant text and explains its intended effect. This repository accompanies the USENIX Security '27 paper.

- **Detection.** Training 0.6B–1.7B models on PT reasoning traces from `gpt-oss-120b` improved out-of-distribution F1 by 19.9 percentage points over vanilla fine-tuning. The 0.6B detector has 120 times fewer parameters than the SmishX baseline and ran about 26 times faster (Table 16).
- **Explanation.** In a between-subjects user study (196 participants, 5,096 trials), participants who received PT explanations improved their later unaided detection accuracy from 0.794 to 0.842 (p = .020).

## Reviewer quick start

**Run all 16 result groups on CPU in about two minutes after setup.** The scripts use released predictions, annotations, device measurements and participant responses. You need neither a GPU nor API keys for this run.

Use Bash on Linux x86-64 (tested on Ubuntu 24.04) with curl and internet access. Run commands from the directory containing `setup.sh`. Setup installs [uv](https://docs.astral.sh/uv/) if needed. Choose one of the following options.

**Public evaluation (default).** This run skips Romance and downloads any missing public training files automatically.

```bash
bash setup.sh && bash main_exp_scripts/all_results.sh --no-romance
```

**Full evaluation with Romance.** We purchased the 500 legitimate conversations in the Romance dataset from SwipeStats. The terms of our purchase allow research use but do not explicitly permit public redistribution. We therefore store these conversations and the associated model outputs in a [restricted Zenodo record](https://zenodo.org/records/25156471).

The public record describes the dataset. **Downloading the patch requires the private Zenodo access link supplied separately to authorized reviewers.** Read [the data-use notice](DATA_LICENSES.md), use that link to save `scambridge-romance.tar.gz` to `~/Downloads`, then run these commands from the project root in a private working copy.

```bash
bash setup.sh &&
bash data/download_training_data.sh &&
tar -xzf "$HOME/Downloads/scambridge-romance.tar.gz" -C "$HOME/Downloads" &&
.venv/bin/python "$HOME/Downloads/scambridge-romance/apply.py" "$PWD" &&
bash main_exp_scripts/all_results.sh --with-romance
```

After applying the patch, switch modes by changing the flag on the final command. Romance remains optional.

| Mode | Figures 2 and 10 and Table 2 | Appendix H feature availability | Output directory |
| --- | --- | --- | --- |
| `--no-romance` | PsyScam and EPhishLLM | PsyScam, EPhishLLM and SmishX | `outputs/` |
| `--with-romance` | Adds the Romance panels and column | Adds the Romance row | `outputs/with-romance/` |

Both modes use the original checkpoints, including models trained with Romance. Reproducing the 19.9-point F1 improvement requires all three datasets.

A successful run prints **`Summary: 16 passed, 0 failed.`** This confirms that all scripts completed. Compare the numerical results in the individual logs with the paper.

| What to inspect | Public location | Example |
| --- | --- | --- |
| Numerical tables and statistics | `outputs/logs/<script>.log` | `outputs/logs/table1_detection.log` |
| Figures and JSON summaries, where generated | `outputs/<script>/` | `outputs/fig6_precision_recall/precision_recall_plane.pdf` |
| Run status | `outputs/logs/all_results.log` | One line per result group |

If a group fails, the suite finishes the other groups, prints the error and a command to retry, then exits with a nonzero status. Each run replaces its log. Use `--out` to keep separate runs.

[Try a message](#try-a-message) · [Paper results](#reproducing-the-paper-results) · [Fresh inference](#run-fresh-inference) · [Data](#data) · [Training](#training-from-scratch) · [Repository guide](#repository-guide)

## Try a message

Run this from the repository root to classify a message and explain the prediction on CPU. This example needs `tar`, about 8 GB of RAM and 15 GB of free disk space including setup. Skip the first command if you already installed Ollama with this script.

```bash
bash setup.sh --ollama
bash main_exp_scripts/demo.sh --message 'Your bank account has been suspended. Call now to verify your identity.'
```

The first run downloads the Qwen3-0.6B detector and explainer (about 2.4 GB total). The script starts a local Ollama server, prints a prediction and explanation, then stops the server. A successful run prints `Prediction: scam` or `Prediction: legitimate`, followed by `Explanation:` and the generated text. The models sample their responses, so both the label and wording can vary. For example, the explanation may flag “Call now” as an urgency cue.

Replace the quoted text to try another message. Use synthetic examples because shell history may retain the command. Append `--gpu 0` to use an NVIDIA GPU. No API keys or training data are needed.

## Reproducing the paper results

After setup, run any command below from the repository root to print that group’s results directly. The commands use public data by default. Append `--with-romance` for the full version, for example `bash main_exp_scripts/table2_ood_loo.sh --with-romance`. GPU time estimates assume one RTX PRO 6000 with eight concurrent requests unless indicated otherwise.

| Paper result | Command | CPU (saved) | Fresh inference |
| --- | --- | --- | --- |
| Figures 2 and 10 — PT counts per message and frequency of each technique | `bash main_exp_scripts/fig2_pt_distribution.sh` | 5 s | Uses saved annotations |
| Tables 1 and 14 — PsyScam detection, false positives by message type and the Any-PT heuristic | `bash main_exp_scripts/table1_detection.sh` | 10 s | ~6 h (vLLM ~2.5 h) |
| Figure 3 — commercial models with the plain vs the PT-guided prompt, with paired bootstrap tests | `bash main_exp_scripts/fig3_commercial_pt_prompt.sh` | 10 s | 10–20 h with APIs (~US$30–60) |
| Figure 5 — PT identification | `bash main_exp_scripts/fig5_pt_reasoning.sh` | 15 s | ~7 h |
| Figure 6 — precision–recall trade-offs for the students and PT-guided teacher | `bash main_exp_scripts/fig6_precision_recall.sh` | 3 s | Runs Table 1 |
| Table 2 — leave-one-dataset-out generalization | `bash main_exp_scripts/table2_ood_loo.sh` | 5 s | ~7 h |
| Table 3 — precision and recall out of distribution | `bash main_exp_scripts/table3_ood_failure_modes.sh` | 5 s | ~1.5 h |
| Table 8 — [explanation quality](#explainer-evaluation-table-8) (AlignScore and BERTScore) | `bash main_exp_scripts/table8_explainer_quality.sh` | 1 s | Requires metric models |
| Table 9 — deployment evidence, training counts and cost inputs | `bash main_exp_scripts/table9_deployability.sh` | 1 s | Runs Table 16 |
| Tables 10, 17 and 18 — [PILFER and Phishpedia composition](eval_detector/fusion/PILFER.md) and feature availability (Appendix H) | `bash main_exp_scripts/table10_pilfer_fusion.sh` | 40 s | ~8.5 h |
| Table 11 — ablation of the distillation components (and the in-domain ablation) | `bash main_exp_scripts/distillation_ablation.sh` | 5 s | ~25 min (vLLM) |
| Table 12 — F1 under evasion attacks | `bash main_exp_scripts/evasion_attacks.sh` | 5 s | ~30 min (vLLM) |
| Table 13 — false negatives by annotated PT count | `bash main_exp_scripts/low_pt_fn.sh` | 10 s | Uses saved predictions |
| Table 15 — [on-device deployment](on_device/README.md) | `bash main_exp_scripts/on_device_deployment.sh` | 1 s | Uses device measurements |
| Table 16 — SmishX accuracy and latency | `bash main_exp_scripts/table16_smishx.sh` | 1 s | Three models, two runs each |
| User study — Tables 4–7, Figures 8, 9 and 11, Appendices I and J | `bash main_exp_scripts/user_study.sh` | 15 s | Uses participant responses |

For Table 16, the mean latencies over 1,200 recorded requests per model are 2.89 s for Qwen3-1.7B and 3.70 s for DeepSeek-R1-1.5B. The paper reports 2.83 s and 2.86 s, respectively.

The user-study log includes additional statistics for Table 5 Panel B and the full demographics from Appendix J. The 30-explanation human audit is excluded because its completed records are unavailable.

## Run fresh inference

Choose one backend. Each check downloads the Qwen3-0.6B detector, starts a local server, classifies four PsyScam messages and stops the server.

**Ollama** works on CPU for the smoke test and needs `tar`. Append `--gpu 0` to use a GPU.

```bash
bash setup.sh --ollama
bash main_exp_scripts/smoke_test.sh
```

**vLLM** requires an NVIDIA GPU. Use it for the Table 1 Gemma3 baselines and the adapters in Tables 11 and 12. Replace `0` with a free GPU index from `nvidia-smi`.

```bash
bash setup.sh --vllm
bash main_exp_scripts/smoke_test.sh --backend vllm --gpu 0 --out outputs/vllm_smoke
```

Add `--mode rerun` to regenerate predictions. This example uses vLLM for the Table 1 students and writes to a separate directory.

```bash
bash main_exp_scripts/table1_detection.sh --mode rerun --backend vllm --gpu 0 --out outputs/table1_rerun
```

Scripts resume from files under `<out>/runs/` and use released outputs for rows without new predictions. For a shorter check, add `--limit 50` and choose a different `--out` directory. Fresh phone measurements require the devices and Xcode.

### Experiment requirements

Allow about 8 GB of GPU memory for the small models, 20 GB for Table 10 and 65 GB for the teacher. On a shared GPU, you can lower vLLM's memory fraction with `GPU_MEM_UTIL` (default `0.85`).

| To regenerate | Additional steps |
| --- | --- |
| Teacher predictions | Set `WITH_TEACHER=1` on the experiment command. |
| Commercial models in Table 1 and Figure 3 | Set `WITH_API=1` and supply the [API keys](#api-keys). Requests incur charges and current model versions may differ. |
| SVM and RoBERTa in Table 2 | Run `bash setup.sh --baselines`. Use `--with-romance --retrain` to retrain the original baselines. |
| Table 9 server timing | Training times and phone measurements remain fixed. Use `--gpu-hour-usd RATE` to estimate training cost excluding teacher generation and setup. |
| Table 11 adapters | After `bash setup.sh --train`, use `--setting in_domain --retrain` for PsyScam alone or `--with-romance --retrain` for both settings. |
| Table 12 attacks and judge labels | Add `--regenerate-attacks` (about 70 GB of GPU memory and 2–3 hours). Set only `WITH_TEACHER=1` to rejudge the released rewrites. |
| Table 16 latency | Timing runs separately after accuracy with `LATENCY_WORKERS=1`. The SmishX baseline comes from its paper and uses three classes. ScamBridge groups phishing and spam together. |

### API keys

Commercial models read `OPENAI_API_KEY`, `GEMINI_API_KEY` and `ANTHROPIC_API_KEY` from the environment or `config/keys.py`. Local Ollama and vLLM inference requires no commercial API keys.

### Explainer evaluation (Table 8)

The quick start averages 200 released scores per method. To rescore the saved explanations, use the metric environment.

```bash
bash setup.sh --explainer-metrics
bash main_exp_scripts/table8_explainer_quality.sh --rescore --gpu 0 --out outputs/explainer_rescore
```

To generate and score new explanations, install the backend and metric environment together.

```bash
bash setup.sh --ollama --explainer-metrics
bash main_exp_scripts/table8_explainer_quality.sh --mode rerun --gpu 0 --out outputs/explainer_rerun
```

Both options download and verify the ~4.9 GB AlignScore checkpoint. Use `METRICS_DEVICE=cpu` for CPU scoring. New explanations use saved teacher predictions unless you set `WITH_TEACHER=1`. The shuffled baseline needs at least two examples when using `--limit`.

**Why Just-PT scores differ.** The original template builder expected spaces in PT names and produced a fallback sentence for 199 of 200 messages. New scoring normalizes underscores. On the released explanations this changes Just-PT AlignScore from 0.083 to 0.696 and BERTScore from −0.032 to 0.011. ScamBridge and Shuffled Gold retain their displayed scores. With the correction, Just-PT exceeds ScamBridge on AlignScore.

## Data

The public archive includes the evaluation data, saved predictions and [training data](https://huggingface.co/datasets/ZhiqiEliWang/scambridge-training-data). You can inspect the per-model predictions in `results/`.

The public Romance subset contains only the 500 ScamDigger scam examples. The gated patch restores the original training and test splits, including 500 legitimate SwipeStats conversations, along with the corresponding model predictions.

**Keep patched copies private.** The patch changes files tracked by Git. Do not commit them. To restore the public inputs, run the following command.

```bash
.venv/bin/python "$HOME/Downloads/scambridge-romance/apply.py" --remove "$PWD"
```

The downloaded patch, generated outputs and trained weights remain on disk. Keep them private.

## Training from scratch

The following commands list the training targets and train one detector after the quick start.

```bash
bash setup.sh --train
bash train_detector/train_detectors.sh list
bash train_detector/train_detectors.sh --gpus 0 qwen3_0.6b_psyscam
```

Reruns prefer local checkpoints in `models/retrained/` when available. See the [training guide](train_detector/README.md) for the 12 public targets, all 30 targets with `--with-romance`, the explainer, gated-model access and export.

## Repository guide

| Task | Where to look |
| --- | --- |
| Run a paper experiment | [Reproduction scripts](main_exp_scripts/) |
| Inspect prompts and model settings | [Prompt catalog](PROMPTS.md), [evaluation configurations](config/evals/) and [model registry](llm_query/model_registry.py) |
| Prepare training data and models | [Detector](train_detector/) and [explainer](train_explainer/) |
| Inspect scoring and plotting | [Detector evaluation](eval_detector/) and [explainer evaluation](eval_explainer/) |
| Review the study design | [Study materials](user_study/user_study_materials/) and [analysis](user_study/analysis.py) |

## License

The original ScamBridge software and documentation are released under the [MIT License](LICENSE). Third-party datasets and model weights remain subject to their own terms. The [SwipeStats data restrictions](DATA_LICENSES.md#swipestats-conversation-data) apply to the gated conversations and any excerpts in training examples and saved outputs.
