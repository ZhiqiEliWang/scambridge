"""Figure 2 (number of teacher-identified PTs per message, by scenario and class), the class means, and the test-set
sizes and message lengths of Section 4.1 ("Datasets").

    python -m eval_detector.fig2_pt_distribution --out DIR

PT counts come from eval_detector/dataset_pt_count.py: the teacher's (gpt-oss-120b) outputs on every train message
(data/fine_tuning_data/distillation_sft_mixture_v1_no_filter) and on every test message (the teacher rows of
results/evals/ID_performance_*).
"""
import argparse
import json
import statistics
from pathlib import Path

from eval_detector.model_outputs import read_jsonl
from eval_detector import dataset_pt_count as dpc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory for the PDF and the JSON summary")
    args = ap.parse_args()
    out = Path(args.out)

    summaries = [dpc.summarize_dataset(name, dpc.DEFAULT_TRAIN_DIR, dpc.DEFAULT_RESULTS_ROOT)
                 for name in dpc.DATASET_SPECS]
    pdf = dpc.save_combined_distribution_plot(summaries, out / "all_datasets_pt_count_distribution.pdf")
    (out / "pt_count_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")

    for summary in summaries:
        dpc.print_dataset_summary(summary)

    print(f"\nFigure written to {pdf}")

    print("\nMean #PTs per message (the dashed lines)")
    print(f"{'Scenario':<18}{'Scam':<9}{'Benign'}")
    for s in summaries:
        means = [dpc.compute_class_pt_stats(s, label)["avg_pt_count"] for label in (1, 0)]
        print(f"{s['plot_title']:<18}{means[0]:<9.4f}{means[1]:.4f}")

    print("\nSection 4.1 test sets: scam/benign messages and message length in words (whitespace-separated)")
    print(f"{'Dataset':<12}{'Scam':<7}{'Benign':<8}{'Median words':<14}{'Mean words'}")
    for name, spec in dpc.DATASET_SPECS.items():
        rows = read_jsonl(Path(spec["train_gt_file"]).with_name("test.jsonl"))
        words = [len(r["message"].split()) for r in rows]
        counts = [sum(r["label"] == label for r in rows) for label in (1, 0)]
        median = statistics.median(words)
        print(f"{spec['display_name']:<12}{counts[0]:<7}{counts[1]:<8}{median:<14g}{statistics.mean(words):.1f}")


if __name__ == "__main__":
    main()
