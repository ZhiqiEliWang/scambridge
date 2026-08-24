"""
Count teacher-predicted PT totals per row and summarize them by ground-truth label.

Train data comes from distillation mixtures where the teacher response is stored
inside the assistant message and needs JSON extraction before Pydantic parsing.
Ground-truth labels for train rows are recovered from the original train JSONL.
Test data comes from evaluation JSONL files produced by the teacher model and
already includes the ground-truth label.

Example:
    python -m eval_detector.dataset_pt_count
    python -m eval_detector.dataset_pt_count --dataset psyscam
"""

import argparse
import json
from collections import Counter
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config.viz_config as viz_config
from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.templates import ScamClassificationResponse

viz_config.set_paper_style()


PT_NAMES = [
    "Authority and Impersonation",
    "Consistency",
    "Fear and Intimidation",
    "Liking",
    "Phantom Riches",
    "Pretext and Trust",
    "Reciprocity",
    "Social Proof",
    "Urgency and Scarcity",
]

DEFAULT_TRAIN_DIR = Path("data/fine_tuning_data/distillation_sft_mixture_v1")
DEFAULT_RESULTS_ROOT = Path("results/evals")
DEFAULT_OUTPUT_FILE = Path("results/evals/dataset_pt_count_summary.json")
DEFAULT_PLOT_DIR = Path("results/evals/dataset_pt_count_plots")
DEFAULT_COMBINED_PLOT_FILE = Path("results/evals/dataset_pt_count_plots/all_datasets_pt_count_distribution.pdf")
DEFAULT_MARKDOWN_TABLE_FILE = Path("results/evals/dataset_pt_count_table.md")
TEACHER_RESULTS_FILE = "teacher-model_gpt-oss_120b.jsonl"

MARKDOWN_TABLE_DATASET_ORDER = ["romance", "psyscam", "ephishllm"]
MARKDOWN_PT_THRESHOLDS = [2, 4, 6]

DATASET_SPECS = {
    "psyscam": {
        "display_name": "PsyScam",
        "plot_title": "General Scams",
        "train_teacher_file": "temp/psyscam_teacher_output.jsonl",
        "train_file": "v1_mixture_psyscam.json",
        "train_gt_file": "data/eval_datasets/psyscam_hybrid_1458/train.jsonl",
        "test_dir": "ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458",
    },
    "ephishllm": {
        "display_name": "EPhishLLM",
        "plot_title": "Phishing Emails",
        "train_teacher_file": "temp/ephishllm_teacher_output.jsonl",
        "train_file": "v1_mixture_ephishllm.json",
        "train_gt_file": "data/eval_datasets/ephishllm_english_1000/train.jsonl",
        "test_dir": "ID_performance_fine_tun_vs_non_finetune_ephishllm_1000",
    },
    "romance": {
        "display_name": "Romance",
        "plot_title": "Dating Message",
        "train_teacher_file": "temp/romance_teacher_output.jsonl",
        "train_file": "v1_mixture_romance.json",
        "train_gt_file": "data/eval_datasets/romance_scams_1000/train.jsonl",
        "test_dir": "ID_performance_fine_tun_vs_non_finetune_romance_scams_1000",
    },
}


def load_json(path: Path) -> Any:
    with path.open("r") as f:
        return json.load(f)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r") as f:
        return [json.loads(line) for line in f]


def extract_first_json_object(text: str) -> Optional[str]:
    if not text:
        return None

    decoder = json.JSONDecoder()
    candidates = [text.strip()]
    if "</think>" in text:
        candidates.insert(0, text.split("</think>", 1)[1].strip())

    for candidate in candidates:
        for idx, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                _, end = decoder.raw_decode(candidate[idx:])
                return candidate[idx : idx + end]
            except JSONDecodeError:
                continue
    return None


def parse_teacher_pt_presence(raw_output: Optional[str]) -> Optional[Dict[str, int]]:
    if not raw_output:
        return None

    cleaned_output = raw_output.strip()
    json_fragment = (
        cleaned_output
        if cleaned_output.startswith("{")
        else extract_first_json_object(cleaned_output)
    )
    if json_fragment is None:
        return None

    parsed = handle_response_with_pydantic(ScamClassificationResponse, json_fragment)
    if "error" in parsed:
        return None

    features = parsed.get("features", {})
    return {
        pt_name: 1 if str(features.get(pt_name, "")).strip() else 0
        for pt_name in PT_NAMES
    }


def get_train_teacher_output(entry: Dict[str, Any]) -> Optional[str]:
    messages = entry.get("messages", [])
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content")
    return None


def get_train_message(entry: Dict[str, Any]) -> Optional[str]:
    messages = entry.get("messages", [])
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        return content[len("Message: ") :] if content.startswith("Message: ") else content
    return None


def load_train_ground_truth_by_message(path: Path) -> Dict[str, int]:
    ground_truth_by_message = {}
    for row in load_jsonl(path):
        message = row.get("message") or row.get("text") or row.get("messages")
        label = row.get("label")
        if label is None:
            label = row.get("labels")
        if label is None:
            label = row.get("scam")
        if message is None or label is None:
            continue
        ground_truth_by_message[str(message)] = int(label)
    return ground_truth_by_message


def load_train_records_from_teacher_output(path: Path) -> List[Dict[str, Any]]:
    records = []
    for row in load_jsonl(path):
        if row.get("meta"):
            continue
        records.append(
            {
                "raw_output": row.get("raw_output_with_pt"),
                "ground_truth": row.get("gt"),
                "source": "train",
            }
        )
    return records


def load_train_records_from_mixture(
    mixture_path: Path,
    train_gt_path: Path,
) -> List[Dict[str, Any]]:
    train_rows = load_json(mixture_path)
    train_ground_truth_by_message = load_train_ground_truth_by_message(train_gt_path)

    records = []
    for entry in train_rows:
        message = get_train_message(entry)
        records.append(
            {
                "raw_output": get_train_teacher_output(entry),
                "ground_truth": train_ground_truth_by_message.get(message) if message is not None else None,
                "source": "train",
            }
        )
    return records


def summarize_pt_counts(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    pt_counter: Counter[int] = Counter()
    gt_pt_counter: Dict[int, Counter[int]] = {0: Counter(), 1: Counter()}
    total_rows = 0
    parsed_rows = 0
    unparsed_rows = 0
    missing_ground_truth_rows = 0

    for record in records:
        total_rows += 1
        ground_truth = record.get("ground_truth")
        if ground_truth is None:
            missing_ground_truth_rows += 1
            continue
        ground_truth = int(ground_truth)

        raw_output = record.get("raw_output")
        parsed_pts = parse_teacher_pt_presence(raw_output)
        if parsed_pts is None:
            unparsed_rows += 1
            continue
        parsed_rows += 1
        pt_count = sum(parsed_pts.values())
        pt_counter[pt_count] += 1
        gt_pt_counter[ground_truth][pt_count] += 1

    return {
        "total_rows": total_rows,
        "parsed_rows": parsed_rows,
        "unparsed_rows": unparsed_rows,
        "missing_ground_truth_rows": missing_ground_truth_rows,
        "pt_count_distribution": {
            str(pt_count): pt_counter.get(pt_count, 0)
            for pt_count in range(len(PT_NAMES) + 1)
        },
        "ground_truth_distribution": {
            str(label): {
                str(pt_count): gt_pt_counter[label].get(pt_count, 0)
                for pt_count in range(len(PT_NAMES) + 1)
            }
            for label in [0, 1]
        },
        "ground_truth_totals": {
            str(label): sum(gt_pt_counter[label].values())
            for label in [0, 1]
        },
    }


def summarize_dataset(dataset_name: str, train_dir: Path, results_root: Path) -> Dict[str, Any]:
    dataset_spec = DATASET_SPECS[dataset_name]
    train_teacher_path = Path(dataset_spec["train_teacher_file"])
    train_path = train_dir / dataset_spec["train_file"]
    train_gt_path = Path(dataset_spec["train_gt_file"])
    test_path = results_root / dataset_spec["test_dir"] / TEACHER_RESULTS_FILE

    if not test_path.exists():
        raise FileNotFoundError(f"Test teacher output not found: {test_path}")

    if train_teacher_path.exists():
        train_records = load_train_records_from_teacher_output(train_teacher_path)
        train_source = str(train_teacher_path)
    else:
        if not train_path.exists():
            raise FileNotFoundError(f"Train file not found: {train_path}")
        if not train_gt_path.exists():
            raise FileNotFoundError(f"Train ground-truth file not found: {train_gt_path}")
        train_records = load_train_records_from_mixture(train_path, train_gt_path)
        train_source = str(train_path)

    test_rows = load_jsonl(test_path)

    combined_records = list(train_records)
    for row in test_rows:
        combined_records.append(
            {
                "raw_output": row.get("raw_output"),
                "ground_truth": row.get("ground_truth"),
                "source": "test",
            }
        )

    summary = summarize_pt_counts(combined_records)

    pt_count_table = []
    for pt_count in range(len(PT_NAMES) + 1):
        pt_key = str(pt_count)
        pt_count_table.append(
            {
                "pt_count": pt_count,
                "ground_truth_0_rows": summary["ground_truth_distribution"]["0"][pt_key],
                "ground_truth_1_rows": summary["ground_truth_distribution"]["1"][pt_key],
                "all_rows": summary["pt_count_distribution"][pt_key],
            }
        )

    return {
        "dataset": dataset_name,
        "display_name": dataset_spec["display_name"],
        "plot_title": dataset_spec.get("plot_title", dataset_spec["display_name"]),
        "train_file": train_source,
        "train_ground_truth_file": str(train_gt_path),
        "test_file": str(test_path),
        "summary": summary,
        "pt_count_table": pt_count_table,
    }


def draw_class_mean_lines(ax: plt.Axes, summary: Dict[str, Any]) -> None:
    """Draw a dashed vertical line at each class's mean #PTs, excluded from the legend."""
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for label, color in [(0, palette[0]), (1, palette[1])]:
        mean_pt = compute_class_pt_stats(summary, label)["avg_pt_count"]
        if mean_pt != mean_pt:  # NaN guard
            continue
        ax.axvline(
            mean_pt,
            color=color,
            linestyle="--",
            linewidth=1.5,
            label="_nolegend_",
        )


def save_dataset_distribution_plot(summary: Dict[str, Any], plot_dir: Path) -> Path:
    plot_dir.mkdir(parents=True, exist_ok=True)

    plot_df = pd.DataFrame(summary["pt_count_table"])
    current_width, current_height = plt.rcParams["figure.figsize"]
    fig, ax = plt.subplots(figsize=(current_width * 0.75, current_height * 0.6))

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bar_width = 0.92
    x_values = plot_df["pt_count"].to_numpy()
    benign_values = plot_df["ground_truth_0_rows"].to_numpy()
    scam_values = plot_df["ground_truth_1_rows"].to_numpy()

    ax.bar(
        x_values,
        benign_values,
        width=bar_width,
        color=palette[0],
        alpha=0.75,
        label="Benign",
        linewidth=0,
    )
    ax.bar(
        x_values,
        scam_values,
        width=bar_width,
        color=palette[1],
        alpha=0.75,
        label="Scam",
        linewidth=0,
    )

    draw_class_mean_lines(ax, summary)

    ax.set_title(summary["plot_title"])
    ax.set_xlabel("Number of PT")
    ax.set_ylabel("Number of Samples")
    ax.set_xticks(x_values)
    ax.set_xlim(-0.5, len(PT_NAMES) - 0.5)
    ax.legend(title=None, frameon=True)

    output_path = plot_dir / f"{summary['dataset']}_pt_count_distribution.pdf"
    viz_config.save_fig(output_path)
    plt.close()
    return output_path


def draw_distribution_bars(ax: plt.Axes, summary: Dict[str, Any], show_legend: bool) -> None:
    plot_df = pd.DataFrame(summary["pt_count_table"])
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bar_width = 0.92
    x_values = plot_df["pt_count"].to_numpy()
    benign_values = plot_df["ground_truth_0_rows"].to_numpy()
    scam_values = plot_df["ground_truth_1_rows"].to_numpy()

    ax.bar(
        x_values,
        benign_values,
        width=bar_width,
        color=palette[0],
        alpha=0.75,
        label="Benign",
        linewidth=0,
    )
    ax.bar(
        x_values,
        scam_values,
        width=bar_width,
        color=palette[1],
        alpha=0.75,
        label="Scam",
        linewidth=0,
    )

    draw_class_mean_lines(ax, summary)

    ax.set_xticks(x_values)
    ax.set_xlim(-0.5, len(PT_NAMES) - 0.5)
    ax.set_title(summary["plot_title"])
    ax.set_ylabel("")
    if not show_legend and ax.get_legend() is not None:
        ax.get_legend().remove()


def save_combined_distribution_plot(
    summaries: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    current_width, current_height = plt.rcParams["figure.figsize"]
    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(summaries),
        sharey=True,
        figsize=(current_width, current_height * 0.8),
    )
    if len(summaries) == 1:
        axes = [axes]

    legend_handles = None
    legend_labels = None
    for ax, summary in zip(axes, summaries):
        draw_distribution_bars(ax, summary, show_legend=False)
        handles, labels = ax.get_legend_handles_labels()
        if handles and labels:
            legend_handles = handles
            legend_labels = labels

    for ax in axes:
        ax.set_xlabel("")
    fig.supxlabel("Number of PT")
    fig.supylabel("Number of Samples")

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.80, 0.76),
            ncol=1,
            frameon=True,
        )

    viz_config.save_fig(output_path)
    plt.close(fig)
    return output_path


def compute_class_pt_stats(summary: Dict[str, Any], label: int) -> Dict[str, Any]:
    distribution = summary["summary"]["ground_truth_distribution"][str(label)]
    counts_by_pt = {int(pt_count): int(rows) for pt_count, rows in distribution.items()}
    total_rows = sum(counts_by_pt.values())

    if total_rows == 0:
        return {
            "total_rows": 0,
            "avg_pt_count": float("nan"),
            "pt_zero_fraction": float("nan"),
            "thresholds": {threshold: float("nan") for threshold in MARKDOWN_PT_THRESHOLDS},
        }

    avg_pt_count = sum(pt_count * rows for pt_count, rows in counts_by_pt.items()) / total_rows
    pt_zero_fraction = counts_by_pt.get(0, 0) / total_rows
    thresholds = {
        threshold: sum(
            rows for pt_count, rows in counts_by_pt.items() if pt_count >= threshold
        )
        / total_rows
        for threshold in MARKDOWN_PT_THRESHOLDS
    }
    return {
        "total_rows": total_rows,
        "avg_pt_count": avg_pt_count,
        "pt_zero_fraction": pt_zero_fraction,
        "thresholds": thresholds,
    }


def build_markdown_table(summaries: List[Dict[str, Any]]) -> str:
    summaries_by_name = {summary["dataset"]: summary for summary in summaries}
    ordered_names = [
        name for name in MARKDOWN_TABLE_DATASET_ORDER if name in summaries_by_name
    ]
    ordered_names.extend(
        name for name in summaries_by_name if name not in ordered_names
    )

    threshold_headers = [f"PT\u2265{threshold}" for threshold in MARKDOWN_PT_THRESHOLDS]
    header = ["Dataset", "Class", "Avg #PTs", *threshold_headers]
    separator = ["-"] * len(header)

    def fmt_avg(value: float) -> str:
        return "-" if value != value else f"{value:.3f}"

    def fmt_pct(value: float) -> str:
        return "-" if value != value else f"{value * 100:.1f}%"

    lines = [
        "|" + "|".join(header) + "|",
        "|" + "|".join(separator) + "|",
    ]

    class_specs = [("Benign", 0), ("Scam", 1)]
    for name in ordered_names:
        summary = summaries_by_name[name]
        display_name = summary["display_name"]
        for class_idx, (class_label, gt_label) in enumerate(class_specs):
            stats = compute_class_pt_stats(summary, gt_label)
            dataset_cell = display_name if class_idx == 0 else ""
            row_values = [
                dataset_cell,
                class_label,
                fmt_avg(stats["avg_pt_count"]),
                *[fmt_pct(stats["thresholds"][threshold]) for threshold in MARKDOWN_PT_THRESHOLDS],
            ]
            lines.append("|" + "|".join(row_values) + "|")

    return "\n".join(lines) + "\n"


def print_dataset_summary(summary: Dict[str, Any]) -> None:
    print(f"\nDataset: {summary['dataset']}")
    print(f"Total rows: {summary['summary']['total_rows']}")
    print(f"Ground truth 0 rows: {summary['summary']['ground_truth_totals']['0']}")
    print(f"Ground truth 1 rows: {summary['summary']['ground_truth_totals']['1']}")

    benign_avg = compute_class_pt_stats(summary, 0)["avg_pt_count"]
    scam_avg = compute_class_pt_stats(summary, 1)["avg_pt_count"]
    print(f"Avg #PTs - Benign: {benign_avg:.3f}, Scam: {scam_avg:.3f}")

    if summary["summary"]["unparsed_rows"] or summary["summary"]["missing_ground_truth_rows"]:
        print(
            "Skipped rows: "
            f"unparsed={summary['summary']['unparsed_rows']}, "
            f"missing_ground_truth={summary['summary']['missing_ground_truth_rows']}"
        )

    print(
        f"\n{'PT Count':<10} {'Benign':<12} {'Scam':<12} {'All Rows':<12}"
    )
    print("-" * 50)
    for row in summary["pt_count_table"]:
        print(
            f"{row['pt_count']:<10} "
            f"{row['ground_truth_0_rows']:<12} "
            f"{row['ground_truth_1_rows']:<12} "
            f"{row['all_rows']:<12}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report teacher-predicted PT counts per row, grouped by ground-truth label."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", *DATASET_SPECS.keys()],
        default="all",
        help="Dataset to summarize. Default: all supported datasets.",
    )
    parser.add_argument(
        "--train-dir",
        default=str(DEFAULT_TRAIN_DIR),
        help="Directory containing the distillation training JSON files.",
    )
    parser.add_argument(
        "--results-root",
        default=str(DEFAULT_RESULTS_ROOT),
        help="Root directory containing evaluation result folders.",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Path to save the JSON summary.",
    )
    parser.add_argument(
        "--plot-dir",
        default=str(DEFAULT_PLOT_DIR),
        help="Directory to save per-dataset PT distribution PDFs.",
    )
    parser.add_argument(
        "--combined-plot-file",
        default=str(DEFAULT_COMBINED_PLOT_FILE),
        help="Path to save the combined multi-dataset PT distribution PDF.",
    )
    parser.add_argument(
        "--markdown-table-file",
        default=str(DEFAULT_MARKDOWN_TABLE_FILE),
        help="Path to save the per-class PT count markdown table.",
    )
    args = parser.parse_args()

    dataset_names = (
        list(DATASET_SPECS.keys()) if args.dataset == "all" else [args.dataset]
    )

    train_dir = Path(args.train_dir)
    results_root = Path(args.results_root)
    plot_dir = Path(args.plot_dir)

    summaries = [
        summarize_dataset(dataset_name, train_dir=train_dir, results_root=results_root)
        for dataset_name in dataset_names
    ]

    for summary in summaries:
        plot_path = save_dataset_distribution_plot(summary, plot_dir)
        summary["distribution_plot_pdf"] = str(plot_path)

    combined_plot_path = None
    if len(summaries) > 1:
        combined_plot_path = save_combined_distribution_plot(
            summaries,
            Path(args.combined_plot_file),
        )

    output = {
        "teacher_model": "gpt-oss:120b",
        "pt_names": PT_NAMES,
        "datasets": summaries,
    }
    if combined_plot_path is not None:
        output["combined_distribution_plot_pdf"] = str(combined_plot_path)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")

    for summary in summaries:
        print_dataset_summary(summary)

    markdown_table = build_markdown_table(summaries)
    print("\nPer-class PT count summary:\n")
    print(markdown_table)

    markdown_table_path = Path(args.markdown_table_file)
    markdown_table_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_table_path.write_text(markdown_table)

    print(f"Saved summary to: {output_path}")
    print(f"Saved markdown table to: {markdown_table_path}")


if __name__ == "__main__":
    main()
