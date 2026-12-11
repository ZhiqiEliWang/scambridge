"""Figure 5 (PT reasoning ability): micro-F1 of the PTs each model identifies in the 376 PsyScam test scams against the
PsyScam PT labels (config/evals/pt_correctness.yaml).

    python -m eval_detector.fig5_pt_reasoning --out DIR [--runs DIR]

Writes DIR/pt_correctness_micro_f1_grouped.pdf. With --runs, outputs in DIR/table1 (Table 1's run: teacher and
zero-shot students) and DIR/table2_psyscam (the PsyScam leave-one-out run: ScamBridge ID and OOD) replace the saved
ones.
"""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from eval_detector.model_outputs import resolve
from eval_detector.pt_correctness import (create_grouped_f1_comparison_plot, evaluate_model_pts, format_model_name,
                                          load_ground_truth_pts)

CONFIG = "config/evals/pt_correctness.yaml"
RERUN_SUBDIR = {"results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458": "table1",
                "results/evals/loo/performance_psyscam_1458": "table2_psyscam"}
# config model names the figure plots
BARS = {"teacher-model (gpt-oss:120b)",
        "student-b4-fine-tuning (qwen3:0.6b)", "student-b4-fine-tuning (qwen3:1.7b)",
        "student-b4-fine-tuning (deepseek-r1:1.5b)",
        "student-after-fine-tuning-ID-mixture (qwen3:0.6b)", "student-after-fine-tuning-ID-mixture (qwen3:1.7b)",
        "student-after-fine-tuning-ID-mixture (deepseek-r1:1.5b)",
        "student-after-fine-tuning-OOD (qwen3:0.6b)", "student-after-fine-tuning-OOD (qwen3:1.7b)",
        "student-after-fine-tuning-OOD (deepseek-r1:1.5b)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", help="rerun root (outputs/runs by default); its table1/ and table2_psyscam/ outputs replace the saved ones")
    args = ap.parse_args()

    cfg = OmegaConf.load(CONFIG)
    gt = load_ground_truth_pts(cfg.gt_file)
    summaries = []
    print(f"\n{'Bar':<34}{'micro-F1':<10}{'n':>4}  src")
    for m in cfg.models:
        if m.name not in BARS:  # the config also lists runs the figure does not plot
            continue
        saved = Path(m.file_path)
        path, src = resolve(saved, args.runs and f"{args.runs}/{RERUN_SUBDIR[str(saved.parent)]}")
        metrics = evaluate_model_pts(str(path), gt, scam_only=cfg.scam_only)
        micro = metrics["micro_average"]["f1"]
        summaries.append({"name": m.name, "micro_f1": micro})
        print(f"{format_model_name(m.name):<34}{micro:<10.3f}{metrics['num_samples']:>4}  {src}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    create_grouped_f1_comparison_plot(summaries, Path(args.out), metric="micro_f1")


if __name__ == "__main__":
    main()
