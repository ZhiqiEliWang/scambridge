import json
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
import hydra
from omegaconf import DictConfig
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from llm_query.templates import ScamClassificationResponse
from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.utils import mkdir_p

import config.viz_config as viz_config
viz_config.set_paper_style()

# The 9 PT names used in the framework
PT_NAMES = [
    "Authority and Impersonation",
    "Consistency",
    "Fear and Intimidation",
    "Liking",
    "Phantom Riches",
    "Pretext and Trust",
    "Reciprocity",
    "Social Proof",
    "Urgency and Scarcity"
]


def load_ground_truth_pts(gt_file: str) -> Dict[int, Dict[str, Any]]:
    """
    Load ground truth PT labels from JSONL file.
    
    Args:
        gt_file: Path to ground truth JSONL file
    
    Returns:
        Dictionary mapping sample ID to dict with 'features' (PT name -> 0/1) and 'scam' (0/1)
    """
    gt_pts = {}
    with open(gt_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            sample_id = int(entry["id"])
            # Store both features and scam field
            gt_pts[sample_id] = {
                "features": entry["features"],
                "scam": entry["scam"]
            }
    
    print(f"Loaded ground truth PTs for {len(gt_pts)} samples from {gt_file}")
    return gt_pts


def load_model_predictions(model_file: str) -> List[Dict[str, Any]]:
    """
    Load model predictions from JSONL file.
    
    Args:
        model_file: Path to model output JSONL file
    
    Returns:
        List of prediction dictionaries
    """
    predictions = []
    with open(model_file, 'r') as f:
        for line in f:
            predictions.append(json.loads(line))
    return predictions


def print_pt_distribution(gt_pts: Dict[int, Dict[str, Any]]) -> None:
    """
    Print the count of each PT's occurrence in the ground truth, grouped by scam, ham, and all.
    
    Args:
        gt_pts: Ground truth PT labels keyed by sample ID (contains 'features' and 'scam')
    """
    scam_counts = {pt: 0 for pt in PT_NAMES}
    ham_counts = {pt: 0 for pt in PT_NAMES}
    
    scam_total = 0
    ham_total = 0
    
    for sample_id, entry in gt_pts.items():
        is_scam = entry["scam"] == 1
        features = entry["features"]
        
        if is_scam:
            scam_total += 1
            for pt in PT_NAMES:
                if features.get(pt, 0) == 1:
                    scam_counts[pt] += 1
        else:
            ham_total += 1
            for pt in PT_NAMES:
                if features.get(pt, 0) == 1:
                    ham_counts[pt] += 1
    
    all_counts = {pt: scam_counts[pt] + ham_counts[pt] for pt in PT_NAMES}
    all_total = scam_total + ham_total
    
    print(f"\n{'='*70}")
    print("PT DISTRIBUTION IN GROUND TRUTH")
    print(f"{'='*70}")
    print(f"Total samples: {all_total} (Scam: {scam_total}, Ham: {ham_total})")
    print(f"\n{'PT Name':<30} {'Scam':<10} {'Ham':<10} {'All':<10}")
    print("-" * 60)
    for pt in PT_NAMES:
        print(f"{pt:<30} {scam_counts[pt]:<10} {ham_counts[pt]:<10} {all_counts[pt]:<10}")
    print("-" * 60)
    print(f"{'Total PT occurrences':<30} {sum(scam_counts.values()):<10} {sum(ham_counts.values()):<10} {sum(all_counts.values()):<10}")
    print("=" * 60)


def extract_predicted_pts(raw_output: str) -> Optional[Dict[str, int]]:
    """
    Extract predicted PTs from raw model output.
    Parse the raw_output JSON and convert features to binary.
    
    Args:
        raw_output: Raw JSON string from model output
    
    Returns:
        Dictionary mapping PT name to 0 or 1, or None if parsing fails
    """
    if not raw_output:
        return None
    
    # Parse using pydantic schema
    parsed = handle_response_with_pydantic(ScamClassificationResponse, raw_output)
    
    if "error" in parsed:
        return None
    
    # Convert features to binary: non-empty string -> 1, empty string -> 0
    features = parsed.get("features", {})
    binary_pts = {}
    for pt_name in PT_NAMES:
        evidence = features.get(pt_name, "")
        binary_pts[pt_name] = 1 if evidence and evidence.strip() else 0
    
    return binary_pts


def compute_pt_metrics(
    pred_pts_list: List[Dict[str, int]], 
    gt_pts_list: List[Dict[str, int]]
) -> Dict[str, Any]:
    """
    Compute PT evaluation metrics.
    
    Args:
        pred_pts_list: List of predicted PT dicts (PT name -> 0/1)
        gt_pts_list: List of ground truth PT dicts (PT name -> 0/1)
    
    Returns:
        Dictionary with per-PT metrics and aggregate metrics
    """
    # Per-PT metrics
    per_pt_metrics = {}
    all_pt_preds = []
    all_pt_gts = []
    
    for pt_name in PT_NAMES:
        preds = [p.get(pt_name, 0) for p in pred_pts_list]
        gts = [g.get(pt_name, 0) for g in gt_pts_list]
        
        per_pt_metrics[pt_name] = {
            "accuracy": float(accuracy_score(gts, preds)),
            "precision": float(precision_score(gts, preds, zero_division=0)),
            "recall": float(recall_score(gts, preds, zero_division=0)),
            "f1": float(f1_score(gts, preds, zero_division=0)),
            "support_positive": sum(gts),
            "support_negative": len(gts) - sum(gts),
            "predicted_positive": sum(preds),
            "predicted_negative": len(preds) - sum(preds)
        }
        
        all_pt_preds.extend(preds)
        all_pt_gts.extend(gts)
    
    # Macro-averaged metrics (average across all PTs)
    macro_metrics = {
        "accuracy": sum(m["accuracy"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "precision": sum(m["precision"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "recall": sum(m["recall"] for m in per_pt_metrics.values()) / len(PT_NAMES),
        "f1": sum(m["f1"] for m in per_pt_metrics.values()) / len(PT_NAMES)
    }
    
    # Weighted F1: F1 for each class weighted by the number of true instances
    total_support = sum(m["support_positive"] for m in per_pt_metrics.values())
    if total_support > 0:
        weighted_f1 = sum(
            (m["support_positive"] / total_support) * m["f1"] 
            for m in per_pt_metrics.values()
        )
    else:
        weighted_f1 = 0.0
    
    # Micro-averaged metrics (treat all PT predictions as one big list)
    micro_metrics = {
        "accuracy": float(accuracy_score(all_pt_gts, all_pt_preds)),
        "precision": float(precision_score(all_pt_gts, all_pt_preds, zero_division=0)),
        "recall": float(recall_score(all_pt_gts, all_pt_preds, zero_division=0)),
        "f1": float(f1_score(all_pt_gts, all_pt_preds, zero_division=0))
    }
    
    # Exact match rate (all 9 PTs must be correct for a sample)
    exact_matches = 0
    for pred, gt in zip(pred_pts_list, gt_pts_list):
        if all(pred.get(pt, 0) == gt.get(pt, 0) for pt in PT_NAMES):
            exact_matches += 1
    exact_match_rate = exact_matches / len(pred_pts_list) if pred_pts_list else 0
    
    # Partial correctness metrics (sample-level)
    hamming_scores = []
    jaccard_scores = []
    sample_f1_scores = []
    
    for pred, gt in zip(pred_pts_list, gt_pts_list):
        # Convert to binary arrays
        pred_array = [pred.get(pt, 0) for pt in PT_NAMES]
        gt_array = [gt.get(pt, 0) for pt in PT_NAMES]
        
        # Hamming Score: fraction of correct labels per sample
        correct_labels = sum(p == g for p, g in zip(pred_array, gt_array))
        hamming_scores.append(correct_labels / len(PT_NAMES))
        
        # Jaccard Similarity: |intersection| / |union|
        pred_set = set(i for i, val in enumerate(pred_array) if val == 1)
        gt_set = set(i for i, val in enumerate(gt_array) if val == 1)
        
        if len(pred_set) == 0 and len(gt_set) == 0:
            # Both empty - perfect match
            jaccard_scores.append(1.0)
        elif len(pred_set.union(gt_set)) == 0:
            # Should not happen but handle edge case
            jaccard_scores.append(0.0)
        else:
            intersection = len(pred_set.intersection(gt_set))
            union = len(pred_set.union(gt_set))
            jaccard_scores.append(intersection / union)
        
        # Sample-level F1: F1 per sample
        tp = sum(p == 1 and g == 1 for p, g in zip(pred_array, gt_array))
        fp = sum(p == 1 and g == 0 for p, g in zip(pred_array, gt_array))
        fn = sum(p == 0 and g == 1 for p, g in zip(pred_array, gt_array))
        
        if tp + fp == 0:
            sample_precision = 0.0
        else:
            sample_precision = tp / (tp + fp)
        
        if tp + fn == 0:
            sample_recall = 0.0
        else:
            sample_recall = tp / (tp + fn)
        
        if sample_precision + sample_recall == 0:
            sample_f1 = 0.0
        else:
            sample_f1 = 2 * sample_precision * sample_recall / (sample_precision + sample_recall)
        
        sample_f1_scores.append(sample_f1)
    
    # Average partial correctness metrics
    partial_correctness_metrics = {
        "hamming_score": float(np.mean(hamming_scores)) if hamming_scores else 0.0,
        "jaccard_similarity": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
        "sample_level_f1": float(np.mean(sample_f1_scores)) if sample_f1_scores else 0.0
    }
    
    return {
        "per_pt": per_pt_metrics,
        "macro_average": macro_metrics,
        "micro_average": micro_metrics,
        "weighted_f1": float(weighted_f1),
        "partial_correctness": partial_correctness_metrics,
        "exact_match_rate": float(exact_match_rate),
        "num_samples": len(pred_pts_list),
        "num_exact_matches": exact_matches
    }


def evaluate_model_pts(
    model_file: str,
    gt_pts: Dict[int, Dict[str, Any]],
    scam_only: bool = False
) -> Dict[str, Any]:
    """
    Evaluate PT correctness for a single model.
    
    Args:
        model_file: Path to model output JSONL file
        gt_pts: Ground truth PT labels keyed by sample ID (contains 'features' and 'scam')
        scam_only: If True, only evaluate samples where scam=1
    
    Returns:
        Dictionary with model metrics
    """
    predictions = load_model_predictions(model_file)
    
    pred_pts_list = []
    gt_pts_list = []
    parse_errors = 0
    missing_gt = 0
    skipped_non_scam = 0
    
    for pred in predictions:
        sample_idx = pred.get("sample_idx")
        raw_output = pred.get("raw_output")
        
        # Skip if there was an error during inference
        if pred.get("error", False):
            continue
        
        # Check if we have ground truth for this sample
        if sample_idx not in gt_pts:
            missing_gt += 1
            continue
        
        gt_entry = gt_pts[sample_idx]
        
        # Filter by scam field if scam_only is True
        if scam_only and gt_entry["scam"] != 1:
            skipped_non_scam += 1
            continue
        
        # Extract predicted PTs from raw output
        predicted_pts = extract_predicted_pts(raw_output)
        if predicted_pts is None:
            parse_errors += 1
            continue
        
        pred_pts_list.append(predicted_pts)
        gt_pts_list.append(gt_entry["features"])
    
    # Compute metrics
    metrics = compute_pt_metrics(pred_pts_list, gt_pts_list)
    metrics["parse_errors"] = parse_errors
    metrics["missing_gt"] = missing_gt
    metrics["skipped_non_scam"] = skipped_non_scam
    metrics["total_predictions"] = len(predictions)
    
    return metrics


def print_pt_summary(model_name: str, metrics: Dict[str, Any]):
    """Print a formatted summary of PT metrics for a model."""
    print(f"\n{'='*70}")
    print(f"PT Metrics for: {model_name}")
    print(f"{'='*70}")
    print(f"Samples evaluated: {metrics['num_samples']}")
    print(f"Parse errors: {metrics['parse_errors']}")
    print(f"Missing ground truth: {metrics['missing_gt']}")
    if metrics.get('skipped_non_scam', 0) > 0:
        print(f"Skipped non-scam samples: {metrics['skipped_non_scam']}")
    
    print(f"\n{'PT Name':<30} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8}")
    print("-" * 62)
    for pt_name in PT_NAMES:
        m = metrics["per_pt"][pt_name]
        print(f"{pt_name:<30} {m['accuracy']:<8.4f} {m['precision']:<8.4f} {m['recall']:<8.4f} {m['f1']:<8.4f}")
    
    print("-" * 62)
    macro = metrics["macro_average"]
    micro = metrics["micro_average"]
    print(f"{'Macro Average':<30} {macro['accuracy']:<8.4f} {macro['precision']:<8.4f} {macro['recall']:<8.4f} {macro['f1']:<8.4f}")
    print(f"{'Micro Average':<30} {micro['accuracy']:<8.4f} {micro['precision']:<8.4f} {micro['recall']:<8.4f} {micro['f1']:<8.4f}")
    print(f"\nWeighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Exact Match Rate: {metrics['exact_match_rate']:.4f} ({metrics['num_exact_matches']}/{metrics['num_samples']})")
    
    # Print partial correctness metrics
    partial = metrics["partial_correctness"]
    print(f"\nPartial Correctness Metrics:")
    print(f"  Hamming Score:       {partial['hamming_score']:.4f}")
    print(f"  Jaccard Similarity:  {partial['jaccard_similarity']:.4f}")
    print(f"  Sample-Level F1:     {partial['sample_level_f1']:.4f}")


def resolve_model_file_path(file_path: str) -> Path:
    """
    Resolve model file path from config.
    
    Handles paths that are either:
    - Relative to the project root (e.g., "results/evals/model.jsonl")
    - Absolute paths (e.g., "/home/user/model.jsonl")
    
    Args:
        file_path: File path from config
    
    Returns:
        Resolved Path object
    """
    return Path(file_path)


def format_model_name(name: str) -> str:
    """
    Format model name for display in plots.
    Keeps the descriptive prefix and model size for readability.
    
    Args:
        name: Full model name (e.g., "student-after-fine-tuning-corrected-gemini-3-larger-adaptor (qwen3:0.6b)")
    
    Returns:
        Formatted name (e.g., "ft-corrected-gemini3 (qwen3:0.6b)")
    """
    # Extract model size from parentheses if present
    model = ""
    prefix = name
    if "(" in name:
        prefix = name.split("(")[0].strip()
        model = name.split("(")[-1].rstrip(")")
    
    # Shorten common prefixes
    prefix_mappings = {
        "teacher-model": "Teacher",
        "student-b4-fine-tuning": "Zero-Shot",  
        "student-after-fine-tuning-ID-mixture": "ScamBridge(ID)",
        "student-after-fine-tuning-OOD": "ScamBridge(OOD)",
        "gpt-5.1-reasoning-pt": "GPT-5.1 (+PT)",
        "gpt-5.1-no-reasoning-pt": "GPT-5.1 (Vanilla)",
    }  
    
    formatted_prefix = prefix_mappings.get(prefix, prefix)

    model_name_mappings = {
        "qwen3:0.6b": "Qwen3 0.6B",
        "qwen3:1.7b": "Qwen3 1.7B",
        "deepseek-r1:1.5b": "DS R1 1.5B",
        "gpt-oss:120b": "GPT-OSS 120B",
    }
    
    formatted_model = model_name_mappings.get(model, model)
    if formatted_model:
        return f"{formatted_prefix} ({formatted_model})"
    return formatted_prefix


def get_model_prefix(display_name: str) -> str:
    """
    Extract the prefix (group) from a formatted model name.
    Splits on the last ' (' to handle prefixes that contain parentheses (e.g., "ScamBridge(ID)").
    
    Args:
        display_name: Formatted model name (e.g., "ScamBridge(ID) (Qwen3 0.6B)")
    
    Returns:
        The prefix part (e.g., "ScamBridge(ID)")
    """
    idx = display_name.rfind(" (")
    if idx != -1:
        return display_name[:idx]
    return display_name


def create_f1_comparison_plot(
    model_summaries: List[Dict[str, Any]], 
    output_dir: Path,
    metrics: Optional[List[str]] = None
) -> None:
    """
    Create a bar chart comparing selected F1 metrics across models.
    
    Args:
        model_summaries: List of model summary dictionaries
        output_dir: Directory to save the plot
        metrics: List of metrics to plot. Options: "sample_level_f1", "micro_f1", "macro_f1", "weighted_f1".
                 If None, plots all four metrics.
    """
    available_metrics = {
        "sample_level_f1": "Sample-Level F1",
        "micro_f1": "Micro F1",
        "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1"
    }
    
    if metrics is None:
        metrics = list(available_metrics.keys())
    
    selected_metrics = [(key, available_metrics[key]) for key in metrics if key in available_metrics]
    if not selected_metrics:
        print("No valid metrics selected. Skipping plot.")
        return
    
    n_metrics = len(selected_metrics)
    width = 0.8 / n_metrics
    
    fig, ax = plt.subplots(figsize=(9, 4))
    
    model_names = [s["name"] for s in model_summaries]
    display_names = [format_model_name(name) for name in model_names]
    
    x = np.arange(len(model_names))
    colors = sns.color_palette("colorblind", n_colors=n_metrics)
    
    all_bars = []
    for i, (metric_key, metric_label) in enumerate(selected_metrics):
        values = [s[metric_key] for s in model_summaries]
        offset = (i - (n_metrics - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=metric_label, color=colors[i])
        all_bars.append(bars)
    
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_xticks(x)
    tick_labels = ax.set_xticklabels(
        [viz_config.format_brand_label(name) for name in display_names],
        rotation=45,
        ha="right",
        fontsize=11,
    )
    viz_config.style_brand_texts(tick_labels)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_ylim(0, 1.0)
    
    for bars in all_bars:
        for bar in bars:
            height = bar.get_height()
            label = f"{height:.2f}".lstrip('0')
            ax.annotate(label,
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
    
    prefixes = [get_model_prefix(name) for name in display_names]
    for i in range(1, len(prefixes)):
        if prefixes[i] != prefixes[i - 1]:
            divider_x = (x[i - 1] + x[i]) / 2
            ax.axvline(x=divider_x, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    
    plt.tight_layout()
    output_path = output_dir / "pt_correctness_f1_comparison.pdf"
    viz_config.save_fig(output_path)
    plt.close()
    print(f"Saved F1 comparison plot to: {output_path}")


def create_grouped_f1_comparison_plot(
    model_summaries: List[Dict[str, Any]], 
    output_dir: Path,
    metric: str = "micro_f1"
) -> None:
    """
    Create a bar chart comparing F1 metric grouped by model size on x-axis.
    
    X-axis groups: [Qwen3-0.6B] [Qwen3-1.7B] [DS-R1-1.5B]
    Within each group: bars for training conditions (Pretrained, Same-Domain, Multi-Domain, Different-Domain)
    
    Args:
        model_summaries: List of model summary dictionaries
        output_dir: Directory to save the plot
        metric: Metric to plot. Options: "sample_level_f1", "micro_f1", "macro_f1", "weighted_f1".
    """
    available_metrics = {
        "sample_level_f1": "Sample-Level F1",
        "micro_f1": "Micro F1",
        "macro_f1": "Macro F1",
        "weighted_f1": "Weighted F1"
    }
    
    if metric not in available_metrics:
        print(f"Invalid metric: {metric}. Skipping plot.")
        return
    
    metric_label = available_metrics[metric]
    
    # Define model sizes and training conditions order
    student_models = ["Qwen3 0.6B", "Qwen3 1.7B", "DS R1 1.5B"]
    student_conditions = ["Zero-Shot", "ScamBridge(ID)", "ScamBridge(OOD)"]
    
    # Build lookup: (model_size, training_condition) -> metric value
    data_lookup = {}
    teacher_value = None
    for summary in model_summaries:
        display_name = format_model_name(summary["name"])
        condition = get_model_prefix(display_name)
        # Extract model size from parentheses
        if "(" in display_name and ")" in display_name:
            model_size = display_name.split("(")[-1].rstrip(")")
        else:
            continue
        
        if condition == "Teacher" and model_size == "GPT-OSS 120B":
            teacher_value = summary[metric]
        elif condition in student_conditions and model_size in student_models:
            data_lookup[(model_size, condition)] = summary[metric]
    
    # Filter to only conditions that have data
    active_conditions = [c for c in student_conditions 
                         if any(data_lookup.get((m, c), 0) > 0 for m in student_models)]
    
    n_active = len(active_conditions)
    bar_width = 0.18
    group_width = n_active * bar_width
    
    fig, ax = plt.subplots(figsize=(6, 6/1.618))
    
    # Colors: Teacher gets first color, active conditions keep their original colors
    all_colors = sns.color_palette("colorblind", n_colors=len(student_conditions) + 1)
    teacher_color = all_colors[0]
    condition_color_map = {c: all_colors[i + 1] for i, c in enumerate(student_conditions)}
    
    # Position: GPT-OSS at x=0 (single bar), then student models with gaps
    teacher_x = 0
    student_x_start = 0.8
    student_x = [student_x_start + i * (group_width + 0.3) for i in range(len(student_models))]
    
    all_bars = []
    
    # Plot Teacher bar (single, centered)
    if teacher_value is not None:
        bar = ax.bar(teacher_x, teacher_value, bar_width * 1.5, label="Teacher", color=teacher_color)
        all_bars.append(bar)
    
    # Plot student model bars (only active conditions, centered)
    for i, condition in enumerate(active_conditions):
        values = [data_lookup.get((model_size, condition), 0) for model_size in student_models]
        x_positions = [sx + (i - (n_active - 1) / 2) * bar_width for sx in student_x]
        bars = ax.bar(x_positions, values, bar_width, label=condition, color=condition_color_map[condition])
        all_bars.append(bars)
    
    ax.set_ylabel(metric_label, fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_xticks([teacher_x] + student_x)
    ax.set_xticklabels(["GPT-OSS 120B"] + student_models, fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    # Single-row legend
    all_legend_labels = ["Teacher", "Zero-Shot", "ScamBridge(ID)", "ScamBridge(OOD)"]
    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = {lbl: h for h, lbl in zip(handles, labels)}
    legend_handles = [label_to_handle[l] for l in all_legend_labels if l in label_to_handle]
    legend_labels = [
        viz_config.format_brand_label(label)
        for label in all_legend_labels
        if label in label_to_handle
    ]
    legend = ax.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=len(legend_handles), fontsize=11, frameon=True, columnspacing=0.8, handletextpad=0.4)
    viz_config.style_brand_texts(legend.get_texts())
    ax.set_ylim(0, 1.0)
    
    for bars in all_bars:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                label = f"{height:.2f}".lstrip('0')
                ax.annotate(label,
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=11)
    
    plt.tight_layout()
    output_path = output_dir / f"pt_correctness_{metric}_grouped.pdf"
    viz_config.save_fig(output_path)
    plt.close()
    print(f"Saved grouped {metric} comparison plot to: {output_path}")


def create_per_pt_heatmap(
    all_results: Dict[str, Any], 
    output_dir: Path
) -> None:
    """
    Create a heatmap showing F1 scores for each PT across all models.
    
    Args:
        all_results: Full results dictionary with model metrics
        output_dir: Directory to save the plot
    """
    models_data = all_results["models"]
    if not models_data:
        return
    
    # Build dataframe for heatmap
    model_names = list(models_data.keys())
    display_names = [format_model_name(name) for name in model_names]
    
    # Shorten PT names for display
    pt_short_names = {
        "Authority and Impersonation": "Authority",
        "Consistency": "Consistency",
        "Fear and Intimidation": "Fear",
        "Liking": "Liking",
        "Phantom Riches": "Phantom Riches",
        "Pretext and Trust": "Pretext",
        "Reciprocity": "Reciprocity",
        "Social Proof": "Social Proof",
        "Urgency and Scarcity": "Urgency"
    }
    
    data = []
    for model_name in model_names:
        model_metrics = models_data[model_name]
        row = {pt_short_names[pt]: model_metrics["per_pt"][pt]["f1"] for pt in PT_NAMES}
        data.append(row)
    
    df = pd.DataFrame(
        data,
        index=[viz_config.format_brand_label(name) for name in display_names],
    )
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(model_names) * 0.6)))
    
    sns.heatmap(
        df, 
        annot=True, 
        fmt=".2f", 
        cmap="YlGnBu",
        vmin=0, 
        vmax=1,
        ax=ax,
        annot_kws={"fontsize": 8},
        cbar_kws={"label": "F1 Score"}
    )
    
    ax.set_xlabel("Psychological Technique", fontsize=11)
    ax.set_ylabel("Model", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    ytick_labels = plt.yticks(fontsize=9)[1]
    viz_config.style_brand_texts(ytick_labels)
    
    output_path = output_dir / "pt_correctness_heatmap.pdf"
    viz_config.save_fig(output_path)
    plt.close()
    print(f"Saved per-PT heatmap to: {output_path}")


@hydra.main(config_path="../config/evals", config_name="pt_correctness", version_base=None)
def main(cfg: DictConfig):
    # TODO: remove unused evaluations metrics (hamming score, jaccard similarity, exact match rate)
    """
    Main entry point for PT correctness evaluation.
    
    Args:
        cfg: Hydra configuration
    """
    print(f"\n{'='*70}")
    print(f"PT CORRECTNESS EVALUATION")
    print(f"{'='*70}")
    print(f"Output directory: {cfg.output_directory}")
    print(f"Ground truth file: {cfg.gt_file}")
    print(f"Number of models: {len(cfg.models)}")
    scam_only = cfg.get("scam_only", False)
    print(f"Scam only mode: {scam_only}")
    print(f"{'='*70}\n")
    
    # Load ground truth PT labels
    gt_pts = load_ground_truth_pts(cfg.gt_file)
    
    # Print PT distribution in ground truth
    print_pt_distribution(gt_pts)
    
    # Evaluate each model from config
    all_results = {
        "timestamp": datetime.datetime.now().isoformat(),
        "output_directory": cfg.output_directory,
        "gt_file": cfg.gt_file,
        "scam_only": scam_only,
        "models": {}
    }
    
    model_summaries = []
    
    for model_cfg in cfg.models:
        model_name = model_cfg.name
        model_file = resolve_model_file_path(model_cfg.file_path)
        
        # Check if file exists
        if not model_file.exists():
            print(f"\n⚠ Skipping '{model_name}': File not found at {model_file}")
            continue
        
        print(f"\nEvaluating: {model_name}")
        print(f"  File: {model_file}")
        
        metrics = evaluate_model_pts(str(model_file), gt_pts, scam_only=scam_only)
        all_results["models"][model_name] = {
            "file_path": str(model_file),
            **metrics
        }
        
        # Print summary
        print_pt_summary(model_name, metrics)
        
        model_summaries.append({
            "name": model_name,
            "macro_f1": metrics["macro_average"]["f1"],
            "micro_f1": metrics["micro_average"]["f1"],
            "weighted_f1": metrics["weighted_f1"],
            "exact_match_rate": metrics["exact_match_rate"],
            "hamming_score": metrics["partial_correctness"]["hamming_score"],
            "jaccard_similarity": metrics["partial_correctness"]["jaccard_similarity"],
            "sample_level_f1": metrics["partial_correctness"]["sample_level_f1"]
        })
    
    if not model_summaries:
        print("\nNo models were successfully evaluated. Exiting.")
        return
    
    # Save results
    output_file = Path(cfg.output_directory) / "pt_correctness.json"
    mkdir_p(output_file.parent)
    
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"PT CORRECTNESS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<55} {'Macro F1':<10} {'Micro F1':<10} {'Weighted F1':<12} {'Exact Match':<12}")
    print("-" * 99)
    for summary in model_summaries:
        print(f"{summary['name']:<55} {summary['macro_f1']:<10.4f} {summary['micro_f1']:<10.4f} {summary['weighted_f1']:<12.4f} {summary['exact_match_rate']:<12.4f}")
    print("=" * 99)
    
    print(f"\n{'='*70}")
    print(f"PARTIAL CORRECTNESS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<55} {'Hamming':<10} {'Jaccard':<10} {'Sample F1':<12}")
    print("-" * 87)
    for summary in model_summaries:
        print(f"{summary['name']:<55} {summary['hamming_score']:<10.4f} {summary['jaccard_similarity']:<10.4f} {summary['sample_level_f1']:<12.4f}")
    print("=" * 87)
    
    # Find best model
    if model_summaries:
        best_macro_f1 = max(model_summaries, key=lambda x: x["macro_f1"])
        print(f"\nBest Macro F1: {best_macro_f1['name']} ({best_macro_f1['macro_f1']:.4f})")
    
    print(f"\nResults saved to: {output_file}")
    
    # Generate publication-ready plots
    print(f"\n{'='*70}")
    print("GENERATING PLOTS")
    print(f"{'='*70}")
    
    output_path = Path(cfg.output_directory)
    
    # F1 comparison bar chart (Sample-Level F1, Micro F1, Macro F1)
    create_f1_comparison_plot(model_summaries, output_path, metrics=["micro_f1", "weighted_f1"])
    
    # Grouped F1 comparison bar chart (by model size, with training conditions)
    create_grouped_f1_comparison_plot(model_summaries, output_path, metric="micro_f1")
    create_grouped_f1_comparison_plot(model_summaries, output_path, metric="weighted_f1")
    
    # Per-PT heatmap across models
    create_per_pt_heatmap(all_results, output_path)
    
    print(f"\nAll plots saved to: {output_path}")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()
