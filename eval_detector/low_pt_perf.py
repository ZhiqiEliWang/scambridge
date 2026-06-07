"""
Rebuttal question on detector performance on low-PT rows.
Compare detector performance on the full dataset vs. samples with few PTs.

This script uses the teacher model's PT extraction output to identify rows with
`<= threshold` psychological techniques, then evaluates a detector model's scam
classification performance on:
1. all rows
2. only the low-PT subset

Example:
    python -m eval_detector.low_pt_perf

    python -m eval_detector.low_pt_perf \
        --results-dir results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458 \
        --detector-name "student-after-fine-tuning-ID (qwen3:1.7b)"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.templates import ScamClassificationResponse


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

DEFAULT_RESULTS_DIR = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
DEFAULT_TEACHER_NAME = "teacher-model (gpt-oss:120b)"
DEFAULT_DETECTOR_NAME = "student-after-fine-tuning-ID (qwen3:1.7b)"
# DEFAULT_DETECTOR_NAME = "student-after-fine-tuning-ID (qwen3:0.6b)"
DEFAULT_PT_THRESHOLD = 2


def get_model_output_filename(model_name: str) -> str:
    safe_name = (
        model_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(":", "_")
        .replace("/", "_")
    )
    return f"{safe_name}.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r") as f:
        return [json.loads(line) for line in f]


def parse_pt_presence(raw_output: Optional[str]) -> Optional[Dict[str, int]]:
    if not raw_output:
        return None

    parsed = handle_response_with_pydantic(ScamClassificationResponse, raw_output)
    if "error" in parsed:
        return None

    features = parsed.get("features", {})
    return {
        pt_name: 1 if features.get(pt_name, "").strip() else 0
        for pt_name in PT_NAMES
    }


def compute_metrics(ground_truth: List[int], predictions: List[int]) -> Dict[str, float]:
    accuracy = float(accuracy_score(ground_truth, predictions))
    precision = float(precision_score(ground_truth, predictions, zero_division=0))
    recall = float(recall_score(ground_truth, predictions, zero_division=0))
    f1 = float(f1_score(ground_truth, predictions, zero_division=0))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "tpr": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare detector F1 on the full dataset vs. low-PT rows."
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing dataset/model JSONL results.",
    )
    parser.add_argument(
        "--teacher-name",
        default=DEFAULT_TEACHER_NAME,
        help="Teacher model name used to derive PT counts.",
    )
    parser.add_argument(
        "--detector-name",
        default=DEFAULT_DETECTOR_NAME,
        help="Detector model name to evaluate.",
    )
    parser.add_argument(
        "--pt-threshold",
        type=int,
        default=DEFAULT_PT_THRESHOLD,
        help="Keep rows whose teacher-detected PT count is <= this threshold.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSON output path. Defaults inside the results directory.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    teacher_path = results_dir / get_model_output_filename(args.teacher_name)
    detector_path = results_dir / get_model_output_filename(args.detector_name)

    if not teacher_path.exists():
        raise FileNotFoundError(f"Teacher results not found: {teacher_path}")
    if not detector_path.exists():
        raise FileNotFoundError(f"Detector results not found: {detector_path}")

    teacher_rows = load_jsonl(teacher_path)
    detector_rows = load_jsonl(detector_path)

    teacher_pt_counts: Dict[int, int] = {}
    skipped_teacher_rows = 0
    teacher_scam_pt_counts: List[int] = []
    teacher_non_scam_pt_counts: List[int] = []
    for row in teacher_rows:
        parsed_pts = parse_pt_presence(row.get("raw_output"))
        if parsed_pts is None:
            skipped_teacher_rows += 1
            continue
        pt_count = sum(parsed_pts.values())
        teacher_pt_counts[int(row["sample_idx"])] = pt_count
        if int(row["ground_truth"]) == 1:
            teacher_scam_pt_counts.append(pt_count)
        else:
            teacher_non_scam_pt_counts.append(pt_count)

    avg_pt_count = (
        sum(teacher_pt_counts.values()) / len(teacher_pt_counts)
        if teacher_pt_counts
        else 0.0
    )
    avg_scam_pt_count = (
        sum(teacher_scam_pt_counts) / len(teacher_scam_pt_counts)
        if teacher_scam_pt_counts
        else 0.0
    )
    avg_non_scam_pt_count = (
        sum(teacher_non_scam_pt_counts) / len(teacher_non_scam_pt_counts)
        if teacher_non_scam_pt_counts
        else 0.0
    )

    full_ground_truth: List[int] = []
    full_predictions: List[int] = []
    subset_ground_truth: List[int] = []
    subset_predictions: List[int] = []
    missing_teacher_rows = 0

    for row in detector_rows:
        sample_idx = int(row["sample_idx"])
        full_ground_truth.append(int(row["ground_truth"]))
        full_predictions.append(int(row["prediction"]))

        pt_count = teacher_pt_counts.get(sample_idx)
        if pt_count is None:
            missing_teacher_rows += 1
            continue

        if pt_count <= args.pt_threshold:
            subset_ground_truth.append(int(row["ground_truth"]))
            subset_predictions.append(int(row["prediction"]))

    full_metrics = compute_metrics(full_ground_truth, full_predictions)
    subset_metrics = compute_metrics(subset_ground_truth, subset_predictions)

    summary = {
        "results_dir": str(results_dir),
        "teacher_model": args.teacher_name,
        "detector_model": args.detector_name,
        "pt_threshold": args.pt_threshold,
        "counts": {
            "full_rows": len(full_ground_truth),
            "leq_threshold_rows": len(subset_ground_truth),
            "teacher_rows_with_unparseable_pt_output": skipped_teacher_rows,
            "detector_rows_missing_teacher_pt_count": missing_teacher_rows,
        },
        "teacher_pt_stats": {
            "average_pt_count": avg_pt_count,
            "average_pt_count_scam": avg_scam_pt_count,
            "average_pt_count_non_scam": avg_non_scam_pt_count,
        },
        "full_dataset": full_metrics,
        "leq_threshold_subset": subset_metrics,
        "f1_difference": {
            "full_minus_leq_threshold": full_metrics["f1"] - subset_metrics["f1"],
            "leq_threshold_minus_full": subset_metrics["f1"] - full_metrics["f1"],
        },
    }

    output_path = (
        Path(args.output_file)
        if args.output_file
        else results_dir / "low_pt_perf_qwen3_1.7b.json"
    )
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Results dir: {results_dir}")
    print(f"Teacher model: {args.teacher_name}")
    print(f"Detector model: {args.detector_name}")
    print(f"PT threshold: <= {args.pt_threshold}")
    print(f"Full rows: {len(full_ground_truth)}")
    print(f"<= threshold rows: {len(subset_ground_truth)}")
    print(f"Average number of PTs: {avg_pt_count:.6f}")
    print(f"Average number of PTs in scam rows: {avg_scam_pt_count:.6f}")
    print(f"Average number of PTs in non-scam rows: {avg_non_scam_pt_count:.6f}")
    print(f"Accuracy on full dataset: {full_metrics['accuracy']:.6f}")
    print(f"TPR on full dataset: {full_metrics['tpr']:.6f}")
    print(f"F1 on full dataset: {full_metrics['f1']:.6f}")
    print(f"Accuracy on <= threshold rows: {subset_metrics['accuracy']:.6f}")
    print(f"TPR on <= threshold rows: {subset_metrics['tpr']:.6f}")
    print(f"F1 on <= threshold rows: {subset_metrics['f1']:.6f}")
    print(
        "F1 difference (full - <= threshold): "
        f"{summary['f1_difference']['full_minus_leq_threshold']:.6f}"
    )
    print(f"Saved summary to: {output_path}")


if __name__ == "__main__":
    main()
