"""
PT (Psychological Techniques) Correctness Evaluation Script.

Evaluates the agreement between predicted PTs and ground truth PT labels.
Assumes model outputs are already saved (from performance.py or similar).

INPUT:
- output_directory: Directory containing model JSONL output files (from performance.py)
- gt_file: Path to ground truth JSONL file with PT labels (e.g., clean_psyscam_hybrid.jsonl)

OUTPUT:
- pt_correctness.json: Per-model PT metrics (accuracy, precision, recall, F1 for each PT)

USAGE:
    python eval/pt_correctness.py --config-name=pt_correctness
"""

import json
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import hydra
from omegaconf import DictConfig
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from llm_query.templates import ScamClassificationResponse
from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.utils import mkdir_p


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


def load_ground_truth_pts(gt_file: str) -> Dict[int, Dict[str, int]]:
    """
    Load ground truth PT labels from JSONL file.
    
    Args:
        gt_file: Path to ground truth JSONL file
    
    Returns:
        Dictionary mapping sample ID to PT features dict (PT name -> 0 or 1)
    """
    gt_pts = {}
    with open(gt_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            sample_id = int(entry["id"])
            # features is a dict with PT names as keys and 0/1 as values
            gt_pts[sample_id] = entry["features"]
    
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
    
    return {
        "per_pt": per_pt_metrics,
        "macro_average": macro_metrics,
        "micro_average": micro_metrics,
        "exact_match_rate": float(exact_match_rate),
        "num_samples": len(pred_pts_list),
        "num_exact_matches": exact_matches
    }


def evaluate_model_pts(
    model_file: str,
    gt_pts: Dict[int, Dict[str, int]]
) -> Dict[str, Any]:
    """
    Evaluate PT correctness for a single model.
    
    Args:
        model_file: Path to model output JSONL file
        gt_pts: Ground truth PT labels keyed by sample ID
    
    Returns:
        Dictionary with model metrics
    """
    predictions = load_model_predictions(model_file)
    
    pred_pts_list = []
    gt_pts_list = []
    parse_errors = 0
    missing_gt = 0
    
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
        
        # Extract predicted PTs from raw output
        predicted_pts = extract_predicted_pts(raw_output)
        if predicted_pts is None:
            parse_errors += 1
            continue
        
        pred_pts_list.append(predicted_pts)
        gt_pts_list.append(gt_pts[sample_idx])
    
    # Compute metrics
    metrics = compute_pt_metrics(pred_pts_list, gt_pts_list)
    metrics["parse_errors"] = parse_errors
    metrics["missing_gt"] = missing_gt
    metrics["total_predictions"] = len(predictions)
    
    return metrics


def find_model_files(output_dir: str) -> List[Path]:
    """
    Find all model JSONL files in output directory.
    Excludes dataset.jsonl and other non-model files.
    
    Args:
        output_dir: Directory containing model output files
    
    Returns:
        List of paths to model JSONL files
    """
    output_path = Path(output_dir)
    model_files = []
    
    for f in output_path.glob("*.jsonl"):
        # Skip dataset.jsonl
        if f.name == "dataset.jsonl":
            continue
        model_files.append(f)
    
    return sorted(model_files)


def print_pt_summary(model_name: str, metrics: Dict[str, Any]):
    """Print a formatted summary of PT metrics for a model."""
    print(f"\n{'='*70}")
    print(f"PT Metrics for: {model_name}")
    print(f"{'='*70}")
    print(f"Samples evaluated: {metrics['num_samples']}")
    print(f"Parse errors: {metrics['parse_errors']}")
    print(f"Missing ground truth: {metrics['missing_gt']}")
    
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
    print(f"\nExact Match Rate: {metrics['exact_match_rate']:.4f} ({metrics['num_exact_matches']}/{metrics['num_samples']})")


def resolve_model_file_path(file_path: str) -> Path:
    """
    Resolve model file path.
    
    Args:
        file_path: File path from config (relative to project root or absolute)
    
    Returns:
        Resolved Path object
    """
    return Path(file_path)


@hydra.main(config_path="../config/evals", config_name="pt_correctness", version_base=None)
def main(cfg: DictConfig):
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
    print(f"{'='*70}\n")
    
    # Load ground truth PT labels
    gt_pts = load_ground_truth_pts(cfg.gt_file)
    
    # Evaluate each model from config
    all_results = {
        "timestamp": datetime.datetime.now().isoformat(),
        "output_directory": cfg.output_directory,
        "gt_file": cfg.gt_file,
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
        
        metrics = evaluate_model_pts(str(model_file), gt_pts)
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
            "exact_match_rate": metrics["exact_match_rate"]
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
    print(f"{'Model':<55} {'Macro F1':<10} {'Micro F1':<10} {'Exact Match':<12}")
    print("-" * 87)
    for summary in model_summaries:
        print(f"{summary['name']:<55} {summary['macro_f1']:<10.4f} {summary['micro_f1']:<10.4f} {summary['exact_match_rate']:<12.4f}")
    print("=" * 87)
    
    # Find best model
    if model_summaries:
        best_macro_f1 = max(model_summaries, key=lambda x: x["macro_f1"])
        print(f"\nBest Macro F1: {best_macro_f1['name']} ({best_macro_f1['macro_f1']:.4f})")
    
    print(f"\nResults saved to: {output_file}")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()

