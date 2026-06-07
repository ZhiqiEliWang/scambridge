"""
Rebuttal question on failure case characteristics for a detector model.
Analyze detector failure cases against correct predictions.

This script compares:
1. false positives (FP) vs. true positives (TP)
2. true negatives (TN) vs. false negatives (FN)

For each comparison, it summarizes:
- teacher-estimated PT counts
- TF-IDF term differences as a simple lexical fallback

It also compares PT-label correctness for:
- true positives (TP)
- false negatives (FN)

Example:
    python -m eval_detector.failure_case_analysis
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer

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
DEFAULT_GT_PT_FILE = "data/hybrid_data/clean_psyscam_hybrid.jsonl"
DEFAULT_TOP_K_TERMS = 15
DEFAULT_MIN_DF = 2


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


def load_ground_truth_pts(gt_file: Path) -> Dict[int, Dict[str, Any]]:
    gt_pts: Dict[int, Dict[str, Any]] = {}
    with gt_file.open("r") as f:
        for line in f:
            entry = json.loads(line)
            gt_pts[int(entry["id"])] = {
                "features": entry["features"],
                "scam": entry["scam"],
            }
    return gt_pts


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


def compute_pt_metrics(
    pred_pts_list: List[Dict[str, int]],
    gt_pts_list: List[Dict[str, int]],
) -> Dict[str, Any]:
    per_pt_metrics = {}
    all_pt_preds: List[int] = []
    all_pt_gts: List[int] = []

    for pt_name in PT_NAMES:
        preds = [p.get(pt_name, 0) for p in pred_pts_list]
        gts = [g.get(pt_name, 0) for g in gt_pts_list]

        per_pt_metrics[pt_name] = {
            "accuracy": float(accuracy_score(gts, preds)),
            "precision": float(precision_score(gts, preds, zero_division=0)),
            "recall": float(recall_score(gts, preds, zero_division=0)),
            "f1": float(f1_score(gts, preds, zero_division=0)),
            "support_positive": int(sum(gts)),
            "support_negative": int(len(gts) - sum(gts)),
            "predicted_positive": int(sum(preds)),
            "predicted_negative": int(len(preds) - sum(preds)),
        }

        all_pt_preds.extend(preds)
        all_pt_gts.extend(gts)

    macro_metrics = {
        "accuracy": sum(m["accuracy"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "precision": sum(m["precision"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "recall": sum(m["recall"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "f1": sum(m["f1"] for m in per_pt_metrics.values()) / len(PT_NAMES),
    }

    total_support = sum(m["support_positive"] for m in per_pt_metrics.values())
    weighted_f1 = (
        sum((m["support_positive"] / total_support) * m["f1"] for m in per_pt_metrics.values())
        if total_support > 0
        else 0.0
    )

    micro_metrics = {
        "accuracy": float(accuracy_score(all_pt_gts, all_pt_preds)),
        "precision": float(precision_score(all_pt_gts, all_pt_preds, zero_division=0)),
        "recall": float(recall_score(all_pt_gts, all_pt_preds, zero_division=0)),
        "f1": float(f1_score(all_pt_gts, all_pt_preds, zero_division=0)),
    }

    exact_matches = 0
    hamming_scores = []
    jaccard_scores = []
    sample_f1_scores = []

    for pred, gt in zip(pred_pts_list, gt_pts_list):
        if all(pred.get(pt, 0) == gt.get(pt, 0) for pt in PT_NAMES):
            exact_matches += 1

        pred_array = [pred.get(pt, 0) for pt in PT_NAMES]
        gt_array = [gt.get(pt, 0) for pt in PT_NAMES]

        correct_labels = sum(p == g for p, g in zip(pred_array, gt_array))
        hamming_scores.append(correct_labels / len(PT_NAMES))

        pred_set = {i for i, val in enumerate(pred_array) if val == 1}
        gt_set = {i for i, val in enumerate(gt_array) if val == 1}
        if not pred_set and not gt_set:
            jaccard_scores.append(1.0)
        else:
            union = pred_set.union(gt_set)
            jaccard_scores.append(len(pred_set.intersection(gt_set)) / len(union) if union else 0.0)

        tp = sum(p == 1 and g == 1 for p, g in zip(pred_array, gt_array))
        fp = sum(p == 1 and g == 0 for p, g in zip(pred_array, gt_array))
        fn = sum(p == 0 and g == 1 for p, g in zip(pred_array, gt_array))
        sample_precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        sample_recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        sample_f1 = (
            2 * sample_precision * sample_recall / (sample_precision + sample_recall)
            if sample_precision + sample_recall > 0
            else 0.0
        )
        sample_f1_scores.append(sample_f1)

    return {
        "per_pt": per_pt_metrics,
        "macro_average": macro_metrics,
        "micro_average": micro_metrics,
        "weighted_f1": float(weighted_f1),
        "partial_correctness": {
            "hamming_score": float(np.mean(hamming_scores)) if hamming_scores else 0.0,
            "jaccard_similarity": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
            "sample_level_f1": float(np.mean(sample_f1_scores)) if sample_f1_scores else 0.0,
        },
        "exact_match_rate": float(exact_matches / len(pred_pts_list)) if pred_pts_list else 0.0,
        "num_samples": len(pred_pts_list),
        "num_exact_matches": int(exact_matches),
    }


def summarize_numeric(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std": None,
        }

    if len(values) == 1:
        std = 0.0
    else:
        mean = sum(values) / len(values)
        std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))

    return {
        "count": len(values),
        "mean": float(sum(values) / len(values)),
        "median": float(median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "std": float(std),
    }


def label_outcome(ground_truth: int, prediction: int) -> str:
    if ground_truth == 1 and prediction == 1:
        return "TP"
    if ground_truth == 0 and prediction == 0:
        return "TN"
    if ground_truth == 0 and prediction == 1:
        return "FP"
    return "FN"


def compute_tfidf_difference(
    group_a_texts: List[str],
    group_b_texts: List[str],
    group_a_name: str,
    group_b_name: str,
    top_k: int,
    min_df: int,
) -> Dict[str, Any]:
    if not group_a_texts or not group_b_texts:
        return {
            "vocabulary_size": 0,
            f"top_terms_{group_a_name.lower()}_over_{group_b_name.lower()}": [],
            f"top_terms_{group_b_name.lower()}_over_{group_a_name.lower()}": [],
        }

    vectorizer = TfidfVectorizer(stop_words="english", min_df=min_df)
    matrix = vectorizer.fit_transform(group_a_texts + group_b_texts)
    if matrix.shape[1] == 0:
        return {
            "vocabulary_size": 0,
            f"top_terms_{group_a_name.lower()}_over_{group_b_name.lower()}": [],
            f"top_terms_{group_b_name.lower()}_over_{group_a_name.lower()}": [],
        }

    group_a_matrix = matrix[: len(group_a_texts)]
    group_b_matrix = matrix[len(group_a_texts) :]
    feature_names = vectorizer.get_feature_names_out()

    group_a_mean = np.asarray(group_a_matrix.mean(axis=0)).ravel()
    group_b_mean = np.asarray(group_b_matrix.mean(axis=0)).ravel()
    diff = group_a_mean - group_b_mean

    def top_terms(
        scores: np.ndarray,
        left_mean: np.ndarray,
        right_mean: np.ndarray,
        left_name: str,
        right_name: str,
    ) -> List[Dict[str, Any]]:
        order = np.argsort(scores)[::-1]
        rows: List[Dict[str, Any]] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            rows.append(
                {
                    "term": feature_names[idx],
                    f"{left_name.lower()}_mean_tfidf": float(left_mean[idx]),
                    f"{right_name.lower()}_mean_tfidf": float(right_mean[idx]),
                    "difference": float(scores[idx]),
                }
            )
            if len(rows) >= top_k:
                break
        return rows

    return {
        "vocabulary_size": int(len(feature_names)),
        f"top_terms_{group_a_name.lower()}_over_{group_b_name.lower()}": top_terms(
            diff, group_a_mean, group_b_mean, group_a_name, group_b_name
        ),
        f"top_terms_{group_b_name.lower()}_over_{group_a_name.lower()}": top_terms(
            -diff, group_b_mean, group_a_mean, group_b_name, group_a_name
        ),
    }


def build_pair_summary(
    group_a_name: str,
    group_b_name: str,
    groups: Dict[str, List[Dict[str, Any]]],
    top_k_terms: int,
    min_df: int,
) -> Dict[str, Any]:
    group_a_rows = groups[group_a_name]
    group_b_rows = groups[group_b_name]

    group_a_pt_counts = [
        row["teacher_pt_count"]
        for row in group_a_rows
        if row["teacher_pt_count"] is not None
    ]
    group_b_pt_counts = [
        row["teacher_pt_count"]
        for row in group_b_rows
        if row["teacher_pt_count"] is not None
    ]

    group_a_pt_summary = summarize_numeric(group_a_pt_counts)
    group_b_pt_summary = summarize_numeric(group_b_pt_counts)

    group_a_mean = group_a_pt_summary["mean"]
    group_b_mean = group_b_pt_summary["mean"]
    mean_difference = None
    if group_a_mean is not None and group_b_mean is not None:
        mean_difference = float(group_a_mean - group_b_mean)

    tfidf_summary = compute_tfidf_difference(
        group_a_texts=[row["message"] for row in group_a_rows],
        group_b_texts=[row["message"] for row in group_b_rows],
        group_a_name=group_a_name,
        group_b_name=group_b_name,
        top_k=top_k_terms,
        min_df=min_df,
    )

    return {
        "counts": {
            group_a_name: len(group_a_rows),
            group_b_name: len(group_b_rows),
        },
        "teacher_pt_count": {
            group_a_name: group_a_pt_summary,
            group_b_name: group_b_pt_summary,
            f"mean_difference_{group_a_name.lower()}_minus_{group_b_name.lower()}": mean_difference,
        },
        "tfidf_difference": tfidf_summary,
    }


def build_pt_correctness_summary(
    group_name: str,
    rows: List[Dict[str, Any]],
    gt_pts: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    pred_pts_list: List[Dict[str, int]] = []
    gt_pts_list: List[Dict[str, int]] = []
    parse_errors = 0
    missing_gt = 0

    for row in rows:
        sample_idx = row["sample_idx"]
        gt_entry = gt_pts.get(sample_idx)
        if gt_entry is None:
            missing_gt += 1
            continue

        predicted_pts = parse_pt_presence(row.get("raw_output"))
        if predicted_pts is None:
            parse_errors += 1
            continue

        pred_pts_list.append(predicted_pts)
        gt_pts_list.append(gt_entry["features"])

    metrics = compute_pt_metrics(pred_pts_list, gt_pts_list)
    return {
        "group": group_name,
        "parse_errors": parse_errors,
        "missing_gt": missing_gt,
        "total_rows": len(rows),
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze FP/FN characteristics against correct predictions."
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
        help="Detector model name to analyze.",
    )
    parser.add_argument(
        "--gt-pt-file",
        default=DEFAULT_GT_PT_FILE,
        help="Ground-truth PT JSONL used for PT correctness evaluation on TP/FN.",
    )
    parser.add_argument(
        "--top-k-terms",
        type=int,
        default=DEFAULT_TOP_K_TERMS,
        help="Number of top TF-IDF terms to keep for each direction.",
    )
    parser.add_argument(
        "--min-df",
        type=int,
        default=DEFAULT_MIN_DF,
        help="Minimum document frequency for TF-IDF vocabulary.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional JSON output path. Defaults inside the results directory.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    gt_pt_file = Path(args.gt_pt_file)
    teacher_path = results_dir / get_model_output_filename(args.teacher_name)
    detector_path = results_dir / get_model_output_filename(args.detector_name)

    if not teacher_path.exists():
        raise FileNotFoundError(f"Teacher results not found: {teacher_path}")
    if not detector_path.exists():
        raise FileNotFoundError(f"Detector results not found: {detector_path}")
    if not gt_pt_file.exists():
        raise FileNotFoundError(f"Ground-truth PT file not found: {gt_pt_file}")

    teacher_rows = load_jsonl(teacher_path)
    detector_rows = load_jsonl(detector_path)
    gt_pts = load_ground_truth_pts(gt_pt_file)

    teacher_pt_counts: Dict[int, int] = {}
    skipped_teacher_rows = 0
    for row in teacher_rows:
        parsed_pts = parse_pt_presence(row.get("raw_output"))
        if parsed_pts is None:
            skipped_teacher_rows += 1
            continue
        teacher_pt_counts[int(row["sample_idx"])] = int(sum(parsed_pts.values()))

    groups: Dict[str, List[Dict[str, Any]]] = {"TP": [], "TN": [], "FP": [], "FN": []}
    detector_rows_missing_teacher_pt_count = 0

    for row in detector_rows:
        sample_idx = int(row["sample_idx"])
        ground_truth = int(row["ground_truth"])
        prediction = int(row["prediction"])
        outcome = label_outcome(ground_truth, prediction)
        teacher_pt_count = teacher_pt_counts.get(sample_idx)
        if teacher_pt_count is None:
            detector_rows_missing_teacher_pt_count += 1

        groups[outcome].append(
            {
                "sample_idx": sample_idx,
                "message": row.get("message", ""),
                "ground_truth": ground_truth,
                "prediction": prediction,
                "teacher_pt_count": teacher_pt_count,
                "raw_output": row.get("raw_output"),
            }
        )

    summary = {
        "results_dir": str(results_dir),
        "teacher_model": args.teacher_name,
        "detector_model": args.detector_name,
        "gt_pt_file": str(gt_pt_file),
        "counts": {
            "TP": len(groups["TP"]),
            "TN": len(groups["TN"]),
            "FP": len(groups["FP"]),
            "FN": len(groups["FN"]),
            "teacher_rows_with_unparseable_pt_output": skipped_teacher_rows,
            "detector_rows_missing_teacher_pt_count": detector_rows_missing_teacher_pt_count,
        },
        "comparisons": {
            "fp_vs_tp": build_pair_summary(
                group_a_name="FP",
                group_b_name="TP",
                groups=groups,
                top_k_terms=args.top_k_terms,
                min_df=args.min_df,
            ),
            "tn_vs_fn": build_pair_summary(
                group_a_name="TN",
                group_b_name="FN",
                groups=groups,
                top_k_terms=args.top_k_terms,
                min_df=args.min_df,
            ),
        },
        "pt_label_correctness": {
            "TP": build_pt_correctness_summary("TP", groups["TP"], gt_pts),
            "FN": build_pt_correctness_summary("FN", groups["FN"], gt_pts),
        },
    }

    output_path = (
        Path(args.output_file)
        if args.output_file
        else results_dir / "failure_case_analysis_qwen3_1.7b.json"
    )
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Results dir: {results_dir}")
    print(f"Teacher model: {args.teacher_name}")
    print(f"Detector model: {args.detector_name}")
    print(
        "Outcome counts: "
        f"TP={len(groups['TP'])}, TN={len(groups['TN'])}, "
        f"FP={len(groups['FP'])}, FN={len(groups['FN'])}"
    )

    fp_vs_tp = summary["comparisons"]["fp_vs_tp"]
    tn_vs_fn = summary["comparisons"]["tn_vs_fn"]
    print(
        "FP vs TP average PT count: "
        f"{fp_vs_tp['teacher_pt_count']['FP']['mean']:.6f} vs "
        f"{fp_vs_tp['teacher_pt_count']['TP']['mean']:.6f}"
    )
    print(
        "TN vs FN average PT count: "
        f"{tn_vs_fn['teacher_pt_count']['TN']['mean']:.6f} vs "
        f"{tn_vs_fn['teacher_pt_count']['FN']['mean']:.6f}"
    )
    tp_pt = summary["pt_label_correctness"]["TP"]
    fn_pt = summary["pt_label_correctness"]["FN"]
    print(
        "TP PT-label correctness: "
        f"micro-F1={tp_pt['micro_average']['f1']:.6f}, "
        f"weighted-F1={tp_pt['weighted_f1']:.6f}, "
        f"exact-match={tp_pt['exact_match_rate']:.6f}"
    )
    print(
        "FN PT-label correctness: "
        f"micro-F1={fn_pt['micro_average']['f1']:.6f}, "
        f"weighted-F1={fn_pt['weighted_f1']:.6f}, "
        f"exact-match={fn_pt['exact_match_rate']:.6f}"
    )

    fp_terms = fp_vs_tp["tfidf_difference"]["top_terms_fp_over_tp"][:5]
    tp_terms = fp_vs_tp["tfidf_difference"]["top_terms_tp_over_fp"][:5]
    tn_terms = tn_vs_fn["tfidf_difference"]["top_terms_tn_over_fn"][:5]
    fn_terms = tn_vs_fn["tfidf_difference"]["top_terms_fn_over_tn"][:5]

    print("Top FP-over-TP TF-IDF terms:", ", ".join(term["term"] for term in fp_terms) or "None")
    print("Top TP-over-FP TF-IDF terms:", ", ".join(term["term"] for term in tp_terms) or "None")
    print("Top TN-over-FN TF-IDF terms:", ", ".join(term["term"] for term in tn_terms) or "None")
    print("Top FN-over-TN TF-IDF terms:", ", ".join(term["term"] for term in fn_terms) or "None")
    print(f"Saved summary to: {output_path}")


if __name__ == "__main__":
    main()
