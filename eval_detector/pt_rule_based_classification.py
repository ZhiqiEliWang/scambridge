"""
Build a PT rule-based scam classifier from model PT outputs and compare it
against the model's existing predictions.

Rule:
    predict scam (1) if any persuasion technique (PT) is detected,
    otherwise predict non-scam (0).

By default, this reads the teacher model's PT-based evaluation results. The
selected model can be changed later with ``--model-name``.

Example:
    python -m eval_detector.pt_rule_based_classification
    python -m eval_detector.pt_rule_based_classification \
        --model-name "teacher-model (gpt-oss:120b)"
"""

from __future__ import annotations

import argparse
import json
from json import JSONDecodeError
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

DEFAULT_RESULTS_DIR = "results/evals/loo/performance_romance_scams_1000"
DEFAULT_MODEL_NAME = "student-after-fine-tuning-ID (qwen3:0.6b)"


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


def parse_pt_presence(raw_output: Optional[str]) -> Optional[Dict[str, int]]:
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


def compute_binary_metrics(
    ground_truths: List[int],
    predictions: List[int],
) -> Dict[str, Any]:
    tp = sum(gt == 1 and pred == 1 for gt, pred in zip(ground_truths, predictions))
    tn = sum(gt == 0 and pred == 0 for gt, pred in zip(ground_truths, predictions))
    fp = sum(gt == 0 and pred == 1 for gt, pred in zip(ground_truths, predictions))
    fn = sum(gt == 1 and pred == 0 for gt, pred in zip(ground_truths, predictions))
    negative_total = tn + fp
    false_positive_rate = fp / negative_total if negative_total > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(ground_truths, predictions)),
        "precision": float(precision_score(ground_truths, predictions, zero_division=0)),
        "recall": float(recall_score(ground_truths, predictions, zero_division=0)),
        "f1": float(f1_score(ground_truths, predictions, zero_division=0)),
        "false_positive_rate": float(false_positive_rate),
        "counts": {
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "predicted_positive": int(sum(predictions)),
            "predicted_negative": int(len(predictions) - sum(predictions)),
        },
        "num_samples": len(ground_truths),
    }


def get_raw_output(row: Dict[str, Any]) -> Optional[str]:
    raw_output = row.get("raw_output")
    if raw_output:
        return raw_output
    return row.get("raw_output_with_pt")


def evaluate_rule_based_vs_model(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_ground_truths: List[int] = []
    all_model_predictions: List[int] = []

    parsed_ground_truths: List[int] = []
    parsed_model_predictions: List[int] = []
    rule_based_predictions: List[int] = []

    parse_errors = 0

    for row in rows:
        ground_truth = int(row["ground_truth"])
        model_prediction = int(row["prediction"])
        all_ground_truths.append(ground_truth)
        all_model_predictions.append(model_prediction)

        predicted_pts = parse_pt_presence(get_raw_output(row))
        if predicted_pts is None:
            parse_errors += 1
            continue

        parsed_ground_truths.append(ground_truth)
        parsed_model_predictions.append(model_prediction)
        rule_based_predictions.append(1 if any(predicted_pts.values()) else 0)

    if not parsed_ground_truths:
        raise ValueError("No rows had parseable PT output; rule-based evaluation cannot be computed.")

    model_metrics_all_rows = compute_binary_metrics(all_ground_truths, all_model_predictions)
    model_metrics_parsed_rows = compute_binary_metrics(parsed_ground_truths, parsed_model_predictions)
    rule_based_metrics = compute_binary_metrics(parsed_ground_truths, rule_based_predictions)

    return {
        "counts": {
            "total_rows": len(rows),
            "parsed_rows": len(parsed_ground_truths),
            "rows_with_unparseable_pt_output": parse_errors,
        },
        "metrics": {
            "existing_model_all_rows": model_metrics_all_rows,
            "existing_model_parsed_rows": model_metrics_parsed_rows,
            "rule_based_any_pt_parsed_rows": rule_based_metrics,
        },
        "comparison_on_parsed_rows": {
            "accuracy_delta_rule_minus_model": float(
                rule_based_metrics["accuracy"] - model_metrics_parsed_rows["accuracy"]
            ),
            "f1_delta_rule_minus_model": float(
                rule_based_metrics["f1"] - model_metrics_parsed_rows["f1"]
            ),
            "fpr_delta_rule_minus_model": float(
                rule_based_metrics["false_positive_rate"]
                - model_metrics_parsed_rows["false_positive_rate"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare a PT rule-based scam classifier against an existing model result."
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing model evaluation JSONL files.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model name whose PT-based eval results should be analyzed.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSON output path. Defaults inside the results directory.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    model_path = results_dir / get_model_output_filename(args.model_name)

    if not model_path.exists():
        raise FileNotFoundError(f"Model results not found: {model_path}")

    rows = load_jsonl(model_path)
    summary = {
        "results_dir": str(results_dir),
        "model_name": args.model_name,
        "model_results_file": str(model_path),
        "rule": "predict scam (1) if any PT is detected, else predict non-scam (0)",
        **evaluate_rule_based_vs_model(rows),
    }

    output_path = (
        Path(args.output_file)
        if args.output_file
        else results_dir / f"pt_rule_based_comparison_{model_path.stem}.json"
    )
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    counts = summary["counts"]
    all_model = summary["metrics"]["existing_model_all_rows"]
    parsed_model = summary["metrics"]["existing_model_parsed_rows"]
    rule_based = summary["metrics"]["rule_based_any_pt_parsed_rows"]
    comparison = summary["comparison_on_parsed_rows"]

    print(f"Model: {args.model_name}")
    print(f"Results file: {model_path}")
    print(
        "Rows: "
        f"total={counts['total_rows']}, "
        f"parsed={counts['parsed_rows']}, "
        f"unparseable_pt_output={counts['rows_with_unparseable_pt_output']}"
    )
    print(
        "Existing model metrics (all rows): "
        f"accuracy={all_model['accuracy']:.6f}, "
        f"f1={all_model['f1']:.6f}, "
        f"fpr={all_model['false_positive_rate']:.6f}"
    )
    print(
        "Existing model metrics (parsed rows): "
        f"accuracy={parsed_model['accuracy']:.6f}, "
        f"f1={parsed_model['f1']:.6f}, "
        f"fpr={parsed_model['false_positive_rate']:.6f}"
    )
    print(
        "Rule-based any-PT metrics (parsed rows): "
        f"accuracy={rule_based['accuracy']:.6f}, "
        f"f1={rule_based['f1']:.6f}, "
        f"fpr={rule_based['false_positive_rate']:.6f}"
    )
    print(
        "Rule minus model on parsed rows: "
        f"accuracy_delta={comparison['accuracy_delta_rule_minus_model']:.6f}, "
        f"f1_delta={comparison['f1_delta_rule_minus_model']:.6f}, "
        f"fpr_delta={comparison['fpr_delta_rule_minus_model']:.6f}"
    )
    print(f"Saved summary to: {output_path}")


if __name__ == "__main__":
    main()
