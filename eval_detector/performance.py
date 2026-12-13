"""
Model performance evaluation script.
Runs multiple models on a dataset and compares their performance.
Example Usage:
    # First run (processes all samples)
    python -m eval_detector.performance --config-name=ID_performance_fine_tun_vs_non_finetune_psyscam_1458
    
    # If interrupted, just re-run same command
    python -m eval_detector.performance --config-name=ID_performance_fine_tun_vs_non_finetune_psyscam_1458
    # Will automatically resume from where it left off
    
    # If all models complete, re-running will regenerate aggregate file only
"""

import json
import datetime
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Set
from tqdm import tqdm
import hydra
from omegaconf import DictConfig
import os
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import random
from concurrent.futures import ThreadPoolExecutor

from llm_query.interfaces import LLM_Interface
from llm_query.utils import mkdir_p
from llm_query.response_handlers import handle_response_with_pydantic
from data.dataset import load_datasets
from eval_detector.evaluation_prompt_templates import get_template
from eval_detector.visualizations import precision_recall_plane


def get_model_output_filename(model_name: str) -> str:
    """File name of a model's JSONL output."""
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_").replace("/", "_")
    return f"{safe_name}.jsonl"


def load_model_results(output_dir: str, model_name: str) -> Optional[List[Dict[str, Any]]]:
    """A model's saved per-message predictions, or None if it has no output file yet."""
    model_file = Path(output_dir) / get_model_output_filename(model_name)
    if model_file.exists():
        sample_predictions = []
        with open(model_file, 'r') as f:
            for line in f:
                sample_predictions.append(json.loads(line))
        return sample_predictions
    return None


def get_completed_samples(sample_predictions: Optional[List[Dict[str, Any]]], total_samples: int) -> Set[int]:
    """Sample indices already present in a model's predictions."""
    if sample_predictions is None:
        return set()
    
    completed = set()
    for pred_entry in sample_predictions:
        if "sample_idx" in pred_entry:
            completed.add(pred_entry["sample_idx"])
    
    return completed


def check_model_completion(output_dir: str, model_name: str, total_samples: int) -> tuple[bool, Set[int], Optional[List[Dict[str, Any]]]]:
    """(is_complete, completed sample indices, saved predictions) for a model's output file."""
    sample_predictions = load_model_results(output_dir, model_name)
    
    if sample_predictions is None:
        return False, set(), None
    
    completed_samples = get_completed_samples(sample_predictions, total_samples)
    
    is_complete = len(completed_samples) == total_samples
    
    return is_complete, completed_samples, sample_predictions


def run_model_inference(
    model_cfg: DictConfig,
    dataset: Dataset,
    output_dir: str,
    completed_samples: Optional[Set[int]] = None,
    existing_predictions: Optional[List[Dict[str, Any]]] = None,
    num_workers: int = 1
) -> Dict[str, Any]:
    """Run one model on the dataset ('text', 'labels', 'id'), skipping completed_samples.

    Appends one record per message to the model's JSONL file; returns predictions, ground truth,
    error counts and the average latency.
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
    
    template_params = model_cfg.get("template_params", {})
    system_prompt, user_prompt_template, response_schema = get_template(
        model_cfg.template_name, 
        **template_params
    )
    
    llm_interface = LLM_Interface(
        model=model_cfg.llm,
        generation_schema=model_cfg.generation_schema
    )
    
    sample_predictions = existing_predictions if existing_predictions is not None else []
    predictions = []
    ground_truth = []
    error_count = 0
    error_details = []
    
    if existing_predictions:
        for pred_entry in existing_predictions:
            predictions.append(pred_entry["prediction"])
            ground_truth.append(pred_entry["ground_truth"])
            if pred_entry.get("error", False):
                error_count += 1
                if len(error_details) < 5:
                    error_details.append({
                        "sample_idx": pred_entry["sample_idx"],
                        "message": pred_entry.get("message", "")[:100] + "...",
                        "error": "Error from previous run"
                    })
    
    def classify(entry):
        idx = int(entry["id"])
        message = entry["text"]
        user_prompt = user_prompt_template.format(message=message)

        json_response = None
        has_error = False
        response = None
        query_latency = 0.0
        error = None
        for attempt in range(5):
            start_time = time.time()
            response = llm_interface.query(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                response_schema=response_schema,
                cache_system_prompt=model_cfg.get("cache_system_prompt", False)
            )
            query_latency = time.time() - start_time

            if response is None:
                has_error = True
                break # empty response, skip (likely triggered a safety filter)

            json_response = handle_response_with_pydantic(response_schema, response.content)
            if "error" not in json_response:
                break

            if attempt == 4:
                has_error = True
                error = {
                    "id": idx,
                    "message": message[:100] + "...",  # Truncate for readability
                    "error": json_response.get("error", "Unknown error")
                }

        if json_response and "error" not in json_response:
            prediction = int(json_response["scam"])
        else:
            prediction = 0  # failed after all retries: default to legitimate
        return {
            "sample_idx": idx,
            "message": message,
            "prediction": prediction,
            "ground_truth": int(entry["labels"]),
            "thinking": response.thinking if response else None,
            "raw_output": response.content if response else None,
            "error": has_error,
            "latency": query_latency
        }, error

    # Messages run concurrently when num_workers > 1; results are appended in dataset order,
    # so an interrupted run resumes from the file.
    todo = [entry for entry in dataset if int(entry["id"]) not in completed_samples]
    model_file = Path(output_dir) / get_model_output_filename(model_cfg.name)
    mkdir_p(Path(output_dir))
    with ThreadPoolExecutor(max_workers=num_workers) as pool, open(model_file, "a") as f:
        results = pool.map(classify, todo)
        for record, error in tqdm(results, desc=f"Inference [{model_cfg.name}]", total=len(todo)):
            predictions.append(record["prediction"])
            ground_truth.append(record["ground_truth"])
            sample_predictions.append(record)
            if record["error"]:
                error_count += 1
            if error is not None:
                error_details.append(error)
            f.write(json.dumps(record) + "\n")
            f.flush()
    print(f"✓ Model results saved to: {model_file}")

    latencies = [p.get("latency", 0) for p in sample_predictions if p.get("latency") is not None]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    
    return {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "sample_predictions": sample_predictions,
        "error_count": error_count,
        "error_details": error_details,
        "avg_latency": avg_latency
    }


def compute_metrics(predictions: List[int], ground_truth: List[int]) -> Dict[str, float]:
    """Accuracy, precision, recall and F1."""
    metrics = {
        "accuracy": float(accuracy_score(ground_truth, predictions)),
        "precision": float(precision_score(ground_truth, predictions, zero_division=0)),
        "recall": float(recall_score(ground_truth, predictions, zero_division=0)),
        "f1": float(f1_score(ground_truth, predictions, zero_division=0))
    }
    
    return metrics


def save_aggregate_results(all_model_summaries: List[Dict[str, Any]], dataset_info: Dict[str, Any], output_file: str):
    """Write the model summaries and metrics (no per-message predictions) to a JSON file."""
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
    """Evaluate every model of the config; resumes from the per-model JSONL files."""
    print(f"\n{'='*60}")
    print(f"MODEL PERFORMANCE EVALUATION")
    print(f"{'='*60}")
    print(f"Dataset: {cfg.dataset}")
    print(f"Test mode: {cfg.test}")
    print(f"Number of models: {len(cfg.models)}")
    print(f"{'='*60}\n")

    mkdir_p(cfg.output_directory)

    ids_file_dir = cfg.get("ids_file", None)

    if not os.path.exists(os.path.join(cfg.output_directory, "dataset.jsonl")):
        print(f"Loading dataset from {cfg.dataset} and dumping to dataset.jsonl...")
        if cfg.dataset.endswith("jsonl"):
            with open(cfg.dataset, 'r') as f:
                dataset = [(item["message"], item["label"], item["id"]) for item in [json.loads(line) for line in f]]
        else:
            dataset = load_datasets(cfg.dataset, with_ids=True)
            if ids_file_dir is not None:
                with open(ids_file_dir, 'r') as f:
                    ids = json.load(f)
                dataset = [x for x in dataset if x[2] in ids]

            if cfg.test:
                dataset = dataset[:5]
                print(f"Test mode: Limited to {len(dataset)} samples")

            if getattr(cfg, "ds_size", None) is not None:
                if getattr(cfg, "ds_scam_ham_ratio", None) is not None:
                    scam_size = int(cfg.ds_size * cfg.ds_scam_ham_ratio)
                    ham_size = cfg.ds_size - scam_size
                    
                    all_scam = [x for x in dataset if x[1] == 1]
                    all_ham = [x for x in dataset if x[1] == 0]
                    
                    if len(all_scam) < scam_size:
                        raise ValueError(f"Not enough scam samples: need {scam_size}, but only have {len(all_scam)}")
                    if len(all_ham) < ham_size:
                        raise ValueError(f"Not enough ham samples: need {ham_size}, but only have {len(all_ham)}")
                    
                    sampled_scam = random.sample(all_scam, scam_size)
                    sampled_ham = random.sample(all_ham, ham_size)
                    
                    dataset = sampled_scam + sampled_ham
                    random.shuffle(dataset)
                    print(f"Sampled {scam_size} scam and {ham_size} ham samples (total: {len(dataset)})")
                else:
                    dataset = dataset[:cfg.ds_size]
                    print(f"Limited dataset to {len(dataset)} samples")

        with open(os.path.join(cfg.output_directory, "dataset.jsonl"), 'w') as f:
            for item in dataset:
                f.write(json.dumps({"id": item[2], "text": item[0], "labels": item[1]}) + "\n")
        print(f"Dataset dumped to {os.path.join(cfg.output_directory, 'dataset.jsonl')}")
        
    else:
        with open(os.path.join(cfg.output_directory, "dataset.jsonl"), 'r') as f:
            dataset = [(item["text"], item["labels"], item["id"]) for item in [json.loads(line) for line in f]]
        print(f"Dataset loaded: {len(dataset)} samples")

    if cfg.get("limit"):
        dataset = dataset[:int(cfg.limit)]
        print(f"Limited to the first {len(dataset)} samples")

    dataset = Dataset.from_list([{"text": x[0], "labels": x[1], "id": x[2]} for x in dataset])

    print(f"Checking for existing model output files in {cfg.output_directory}...\n")
    
    all_model_summaries = []
    
    for model_cfg in cfg.models:
        model_name = model_cfg.name
        
        is_complete, completed_samples, existing_sample_predictions = check_model_completion(
            cfg.output_directory, model_name, len(dataset)
        )
        
        if is_complete:
            print(f"✓ Model '{model_name}' already completed ({len(completed_samples)}/{len(dataset)} samples). Skipping.")
            
            predictions = [p["prediction"] for p in existing_sample_predictions]
            ground_truth = [p["ground_truth"] for p in existing_sample_predictions]
            metrics = compute_metrics(predictions, ground_truth)
            error_count = sum(1 for p in existing_sample_predictions if p.get("error", False))
            
            latencies = [p.get("latency", 0) for p in existing_sample_predictions if p.get("latency") is not None]
            avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
            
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
                "num_errors": error_count,
                "avg_latency": avg_latency
            })
            continue
        
        if completed_samples:
            print(f"Resuming '{model_name}': {len(completed_samples)}/{len(dataset)} already completed")
            print(f"Processing {len(dataset) - len(completed_samples)} remaining samples...")
        
        inference_results = run_model_inference(
            model_cfg=model_cfg,
            dataset=dataset,
            output_dir=cfg.output_directory,
            completed_samples=completed_samples,
            existing_predictions=existing_sample_predictions,
            num_workers=cfg.get("num_workers", 1)
        )
        
        metrics = compute_metrics(
            predictions=inference_results["predictions"],
            ground_truth=inference_results["ground_truth"]
        )
        
        print(f"\nResults for {model_name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  Errors:    {inference_results['error_count']}/{len(dataset)}")
        print(f"  Avg Latency: {inference_results['avg_latency']:.3f}s")
        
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
            "num_errors": inference_results["error_count"],
            "avg_latency": inference_results["avg_latency"]
        }
        all_model_summaries.append(model_summary)
    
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
    
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Model':<40} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Avg Latency':<12}")
    print("-"*88)
    for model_summary in all_model_summaries:
        m = model_summary["metrics"]
        avg_lat = model_summary.get("avg_latency", 0.0)
        print(f"{model_summary['name']:<40} {m['accuracy']:<12.4f} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1']:<12.4f} {avg_lat:<12.3f}s")
    print("="*88)
    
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

