"""
Model performance evaluation script.
Runs multiple models on a dataset and compares their performance.

OUTPUT STRUCTURE:

1. Individual Model Files (JSONL format, one per model):
    - Filename: <model_name>.jsonl (e.g., "teacher-model_gpt-oss_120b.jsonl")
    - Format: One JSON object per line, each containing:
        * sample_idx: Index of the sample
        * message: Full message text
        * prediction: Model's prediction (0 or 1)
        * ground_truth: True label
        * thinking: Model's reasoning/thinking process
        * raw_output: Raw LLM response
        * error: Whether there was an error
    - These files support auto-resume functionality

2. Aggregate Comparison File (JSON format):
    - Filename: Specified in config (e.g., "performance_comparison.json")
    - Contains: Dataset info, model configs, metrics summary
    - Does NOT contain individual predictions (to keep it lightweight)
    - Regenerated every time the script runs

AUTO-RESUME MECHANISM (2-LEVEL):

Level 1: Complete Model Skip
    - If a model's JSONL file exists with all dataset entries completed
    - Then skip this model entirely

Level 2: Partial Completion Resume
    - If a model's JSONL file exists but NOT all entries are complete
    - Resume from the last processed sample
    - Only process remaining samples
    - Append new predictions to existing JSONL file

Implementation Details:
    - Each model has its own JSONL file for crash recovery
    - After each model completes, its JSONL file is saved
    - Model name should be unique for each llm+template combination
    - Sample indices are tracked to determine which samples are done
    
Example Usage:
    # First run (processes all samples)
    python eval/performance.py --config-name=performance_fine_tune_vs_non_finetune
    
    # If interrupted, just re-run same command
    python eval/performance.py --config-name=performance_fine_tune_vs_non_finetune
    # Will automatically resume from where it left off
    
    # If all models complete, re-running will regenerate aggregate file only
"""

import json
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Set
from tqdm import tqdm
import hydra
from omegaconf import DictConfig
import os
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import random

from llm_query.interfaces import LLM_Interface
from llm_query.utils import mkdir_p
from llm_query.response_handlers import handle_response_with_pydantic
from data.dataset import load_datasets
from eval_detector.evaluation_prompt_templates import get_template
from eval_detector.visualizations import precision_recall_plane


def get_model_output_filename(model_name: str) -> str:
    """
    Generate a safe filename for a model's output file.
    
    Args:
        model_name: Name of the model
    
    Returns:
        Safe filename for the model
    """
    # Replace spaces and special characters with underscores
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_").replace("/", "_")
    return f"{safe_name}.jsonl"


def load_model_results(output_dir: str, model_name: str) -> Optional[List[Dict[str, Any]]]:
    """
    Load existing results for a specific model from its JSONL file.
    
    Args:
        output_dir: Directory containing model output files
        model_name: Name of the model
    
    Returns:
        List of sample predictions or None if file doesn't exist
    """
    model_file = Path(output_dir) / get_model_output_filename(model_name)
    if model_file.exists():
        sample_predictions = []
        with open(model_file, 'r') as f:
            for line in f:
                sample_predictions.append(json.loads(line))
        return sample_predictions
    return None


def save_model_results(output_dir: str, model_name: str, sample_predictions: List[Dict[str, Any]]):
    """
    Save model results to a JSONL file (one sample per line).
    
    Args:
        output_dir: Directory to save model output files
        model_name: Name of the model
        sample_predictions: List of sample prediction dictionaries
    """
    model_file = Path(output_dir) / get_model_output_filename(model_name)
    mkdir_p(Path(output_dir))
    
    with open(model_file, 'w') as f:
        for pred in sample_predictions:
            f.write(json.dumps(pred) + '\n')
    


def get_completed_samples(sample_predictions: Optional[List[Dict[str, Any]]], total_samples: int) -> Set[int]:
    """
    Get set of completed sample indices for a model.
    
    Args:
        sample_predictions: List of sample prediction dictionaries
        total_samples: Total number of samples in dataset
    
    Returns:
        Set of completed sample indices
    """
    if sample_predictions is None:
        return set()
    
    completed = set()
    for pred_entry in sample_predictions:
        if "sample_idx" in pred_entry:
            completed.add(pred_entry["sample_idx"])
    
    return completed


def check_model_completion(output_dir: str, model_name: str, total_samples: int) -> tuple[bool, Set[int], Optional[List[Dict[str, Any]]]]:
    """
    Check if model is already complete or partially done by loading its JSONL file.
    
    Args:
        output_dir: Directory containing model output files
        model_name: Name of the model
        total_samples: Total number of samples in dataset
    
    Returns:
        Tuple of (is_complete, completed_sample_indices, existing_sample_predictions)
    """
    # Load existing results for this model
    sample_predictions = load_model_results(output_dir, model_name)
    
    if sample_predictions is None:
        return False, set(), None
    
    # Check which samples are completed
    completed_samples = get_completed_samples(sample_predictions, total_samples)
    
    # Check if all samples are done
    is_complete = len(completed_samples) == total_samples
    
    return is_complete, completed_samples, sample_predictions


def run_model_inference(
    model_cfg: DictConfig,
    dataset: Dataset,
    output_dir: str,
    completed_samples: Optional[Set[int]] = None,
    existing_predictions: Optional[List[Dict[str, Any]]] = None,
    save_every: int = 1
) -> Dict[str, Any]:
    """
    Run inference for a single model on the entire dataset.
    Supports resuming from previously completed samples.
    
    Args:
        model_cfg: Configuration for this model run
        dataset: Hugging Face dataset with 'text' and 'labels' fields
        output_dir: Directory to save intermediate results
        completed_samples: Set of sample indices already completed (for resume)
        existing_predictions: List of existing prediction records (for resume)
        save_every: Save intermediate results every N samples (default: 10)
    
    Returns:
        Dictionary with predictions, ground truth, and error information
    """
    if completed_samples is None:
        completed_samples = set()
    
    samples_to_process = len(dataset) - len(completed_samples)
    
    print(f"\n{'='*60}")
    print(f"Running inference for model: {model_cfg.name}")
    print(f"LLM: {model_cfg.llm}")
    print(f"Template: {model_cfg.template_name}")
    if completed_samples:
        print(f"Resuming: {len(completed_samples)}/{len(dataset)} already completed")
        print(f"Processing: {samples_to_process} remaining samples")
    print(f"{'='*60}\n")
    
    # Load template using router function
    template_params = model_cfg.get("template_params", {})
    system_prompt, user_prompt_template, response_schema = get_template(
        model_cfg.template_name, 
        **template_params
    )
    
    # Initialize LLM interface
    llm_interface = LLM_Interface(
        model=model_cfg.llm,
        generation_schema=model_cfg.generation_schema
    )
    
    # Storage for results - initialize with existing data if resuming
    sample_predictions = existing_predictions if existing_predictions is not None else []
    predictions = []
    ground_truth = []
    error_count = 0
    error_details = []
    
    # Load existing predictions for completed samples
    if existing_predictions:
        for pred_entry in existing_predictions:
            predictions.append(pred_entry["prediction"])
            ground_truth.append(pred_entry["ground_truth"])
            if pred_entry.get("error", False):
                error_count += 1
                # Reconstruct error details for the first 5 errors
                if len(error_details) < 5:
                    error_details.append({
                        "sample_idx": pred_entry["sample_idx"],
                        "message": pred_entry.get("message", "")[:100] + "...",
                        "error": "Error from previous run"
                    })
    
    # Run inference on each sample
    for entry in tqdm(dataset, desc=f"Inference [{model_cfg.name}]", total=len(dataset)):
        idx = int(entry["id"])
        message = entry["text"]
        label = int(entry["labels"])
        # Skip if already completed
        if idx in completed_samples:
            continue
        
        # Format the prompt
        user_prompt = user_prompt_template.format(message=message)
        
        # Retry logic (up to 5 attempts)
        json_response = None
        has_error = False
        response = None
        for attempt in range(5):
            response = llm_interface.query(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                response_schema=response_schema,
                cache_system_prompt=model_cfg.get("cache_system_prompt", False)
            )

            if response is None:
                has_error = True
                break # empty response, skip (likely triggered a safety filter)

            # Parse response
            json_response = handle_response_with_pydantic(response_schema, response.content)
            
            if "error" not in json_response:
                break
            
            # If last attempt, log the error
            if attempt == 4:
                has_error = True
                error_details.append({
                    "id": idx,
                    "message": message[:100] + "...",  # Truncate for readability
                    "error": json_response.get("error", "Unknown error")
                })
        
        # Extract prediction
        if json_response and "error" not in json_response:
            prediction = int(json_response["scam"])
        else:
            # Failed after all retries - use default prediction
            prediction = 0  # Default to legitimate
            error_count += 1
        
        # Store per-sample prediction with detailed output (similar to llm_query_main.py)
        predictions.append(prediction)
        ground_truth.append(label)
        sample_predictions.append({
            "sample_idx": idx,
            "message": message,
            "prediction": prediction,
            "ground_truth": label,
            "thinking": response.thinking if response else None,
            "raw_output": response.content if response else None,
            "error": has_error
        })
        
        # Save intermediate results periodically
        if len(sample_predictions) % save_every == 0:
            save_model_results(output_dir, model_cfg.name, sample_predictions)
    
    # Final save to ensure all results are persisted
    save_model_results(output_dir, model_cfg.name, sample_predictions)
    print(f"✓ Model results saved to: {Path(output_dir) / get_model_output_filename(model_cfg.name)}")
    
    return {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "sample_predictions": sample_predictions,
        "error_count": error_count,
        "error_details": error_details
    }


def compute_metrics(predictions: List[int], ground_truth: List[int]) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        predictions: List of predicted labels (0 or 1)
        ground_truth: List of ground truth labels (0 or 1)
    
    Returns:
        Dictionary with accuracy, precision, recall, and F1 score
    """
    metrics = {
        "accuracy": float(accuracy_score(ground_truth, predictions)),
        "precision": float(precision_score(ground_truth, predictions, zero_division=0)),
        "recall": float(recall_score(ground_truth, predictions, zero_division=0)),
        "f1": float(f1_score(ground_truth, predictions, zero_division=0))
    }
    
    return metrics


def save_aggregate_results(all_model_summaries: List[Dict[str, Any]], dataset_info: Dict[str, Any], output_file: str):
    """
    Save aggregate comparison results to JSON file (regenerated every time).
    This file contains only model summaries and metrics, not individual predictions.
    
    Args:
        all_model_summaries: List of model summary dictionaries (config + metrics)
        dataset_info: Dataset metadata (name, num_samples, etc.)
        output_file: Path to output JSON file
    """
    output_path = Path(output_file)
    mkdir_p(output_path.parent)
    
    aggregate_results = {
        **dataset_info,
        "timestamp": datetime.datetime.now().isoformat(),
        "models": all_model_summaries
    }
    
    with open(output_path, 'w') as f:
        json.dump(aggregate_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Aggregate results saved to: {output_path}")
    print(f"{'='*60}\n")


@hydra.main(config_path="../config/evals", config_name="performance", version_base=None)
def main(cfg: DictConfig):
    """
    Main entry point for model performance evaluation.
    Supports auto-resume: loads existing results and continues from where it left off.
    
    Args:
        cfg: Hydra configuration
    """
    print(f"\n{'='*60}")
    print(f"MODEL PERFORMANCE EVALUATION")
    print(f"{'='*60}")
    print(f"Dataset: {cfg.dataset}")
    print(f"Test mode: {cfg.test}")
    print(f"Number of models: {len(cfg.models)}")
    print(f"{'='*60}\n")

    mkdir_p(cfg.output_directory)

    ids_file_dir = cfg.get("ids_file", None)

    # Load dataset
    if not os.path.exists(os.path.join(cfg.output_directory, "dataset.jsonl")):
        print(f"Loading dataset from {cfg.dataset} and dumping to dataset.jsonl...")
        if cfg.dataset.endswith("jsonl"): # load directly from jsonl file
            with open(cfg.dataset, 'r') as f:
                dataset = [(item["message"], item["label"], item["id"]) for item in [json.loads(line) for line in f]]
        else:
            dataset = load_datasets(cfg.dataset, with_ids=True)
            if ids_file_dir is not None:
                with open(ids_file_dir, 'r') as f:
                    ids = json.load(f)
                dataset = [x for x in dataset if x[2] in ids]

            # Limit dataset size in test mode
            if cfg.test:
                dataset = dataset[:5]
                print(f"Test mode: Limited to {len(dataset)} samples")

            # Limit dataset size
            if getattr(cfg, "ds_size", None) is not None:
                if getattr(cfg, "ds_scam_ham_ratio", None) is not None:
                    scam_size = int(cfg.ds_size * cfg.ds_scam_ham_ratio)
                    ham_size = cfg.ds_size - scam_size
                    
                    all_scam = [x for x in dataset if x[1] == 1]
                    all_ham = [x for x in dataset if x[1] == 0]
                    
                    # Check if we have enough samples
                    if len(all_scam) < scam_size:
                        raise ValueError(f"Not enough scam samples: need {scam_size}, but only have {len(all_scam)}")
                    if len(all_ham) < ham_size:
                        raise ValueError(f"Not enough ham samples: need {ham_size}, but only have {len(all_ham)}")
                    
                    # Sample from each category
                    sampled_scam = random.sample(all_scam, scam_size)
                    sampled_ham = random.sample(all_ham, ham_size)
                    
                    # Combine and shuffle
                    dataset = sampled_scam + sampled_ham
                    random.shuffle(dataset)
                    print(f"Sampled {scam_size} scam and {ham_size} ham samples (total: {len(dataset)})")
                else:
                    dataset = dataset[:cfg.ds_size]
                    print(f"Limited dataset to {len(dataset)} samples")

        # dump dataset 
        with open(os.path.join(cfg.output_directory, "dataset.jsonl"), 'w') as f:
            for item in dataset:
                f.write(json.dumps({"id": item[2], "text": item[0], "labels": item[1]}) + "\n")
        print(f"Dataset dumped to {os.path.join(cfg.output_directory, 'dataset.jsonl')}")
        
    else: # load dataset from jsonl
        with open(os.path.join(cfg.output_directory, "dataset.jsonl"), 'r') as f:
            dataset = [(item["text"], item["labels"], item["id"]) for item in [json.loads(line) for line in f]]
        print(f"Dataset loaded: {len(dataset)} samples")

    # convert dataset to hf dataset
    dataset = Dataset.from_list([{"text": x[0], "labels": x[1], "id": x[2]} for x in dataset])

    print(f"Checking for existing model output files in {cfg.output_directory}...\n")
    
    # Storage for all model summaries (for final aggregate file)
    all_model_summaries = []
    
    # Run evaluation for each model
    for model_cfg in cfg.models:
        model_name = model_cfg.name
        
        # Check completion status by loading individual model file (Level 1 & 2 of auto-resume)
        is_complete, completed_samples, existing_sample_predictions = check_model_completion(
            cfg.output_directory, model_name, len(dataset)
        )
        
        # Level 1: Skip if model is already complete
        if is_complete:
            print(f"✓ Model '{model_name}' already completed ({len(completed_samples)}/{len(dataset)} samples). Skipping.")
            
            # Load results to add to summary
            predictions = [p["prediction"] for p in existing_sample_predictions]
            ground_truth = [p["ground_truth"] for p in existing_sample_predictions]
            metrics = compute_metrics(predictions, ground_truth)
            error_count = sum(1 for p in existing_sample_predictions if p.get("error", False))
            
            all_model_summaries.append({
                "name": model_name,
                "config": {
                    "llm": model_cfg.llm,
                    "generation_schema": model_cfg.generation_schema,
                    "template_name": model_cfg.template_name,
                    "template_params": dict(model_cfg.get("template_params", {})),
                    "cache_system_prompt": model_cfg.get("cache_system_prompt", False)
                },
                "metrics": metrics,
                "num_errors": error_count
            })
            continue
        
        # Level 2: Resume from where we left off using loaded sample predictions
        if completed_samples:
            print(f"Resuming '{model_name}': {len(completed_samples)}/{len(dataset)} already completed")
            print(f"Processing {len(dataset) - len(completed_samples)} remaining samples...")
        
        # Run inference (will skip completed samples)
        inference_results = run_model_inference(
            model_cfg=model_cfg,
            dataset=dataset,
            output_dir=cfg.output_directory,
            completed_samples=completed_samples,
            existing_predictions=existing_sample_predictions
        )
        
        # Compute metrics
        metrics = compute_metrics(
            predictions=inference_results["predictions"],
            ground_truth=inference_results["ground_truth"]
        )
        
        # Print metrics
        print(f"\nResults for {model_name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  Errors:    {inference_results['error_count']}/{len(dataset)}")
        
        # Store summary for aggregate file
        model_summary = {
            "name": model_cfg.name,
            "config": {
                "llm": model_cfg.llm,
                "generation_schema": model_cfg.generation_schema,
                "template_name": model_cfg.template_name,
                "template_params": dict(model_cfg.get("template_params", {})),
                "cache_system_prompt": model_cfg.get("cache_system_prompt", False)
            },
            "metrics": metrics,
            "num_errors": inference_results["error_count"]
        }
        all_model_summaries.append(model_summary)
    
    # Save aggregate comparison results (regenerated every time)
    dataset_info = {
        "dataset": cfg.dataset,
        "num_samples": len(dataset),
        "test_mode": cfg.test
    }
    save_aggregate_results(
        all_model_summaries,
        dataset_info,
        os.path.join(cfg.output_directory, "performance_comparison.json")
    )
    
    # Print comparison summary
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Model':<40} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("-"*73)
    for model_summary in all_model_summaries:
        m = model_summary["metrics"]
        print(f"{model_summary['name']:<40} {m['accuracy']:<12.4f} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1']:<12.4f}")
    print("="*73)
    
    # Find best model
    if all_model_summaries:
        best_f1_model = max(all_model_summaries, key=lambda x: x["metrics"]["f1"])
        print(f"\nBest F1 Score: {best_f1_model['name']} ({best_f1_model['metrics']['f1']:.4f})")
    print("\nEvaluation complete!")
    print(f"\nIndividual model outputs saved as JSONL files in: {cfg.output_directory}")
    print(f"Aggregate comparison saved to: {os.path.join(cfg.output_directory, 'performance_comparison.json')}")

    if cfg.get("precision_recall_plane", False):
        precision_recall_plane(all_model_summaries, cfg.output_directory, skip_types=["Before Fine-tuning"])
if __name__ == "__main__":
    main()

