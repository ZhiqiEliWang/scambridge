"""
Prompt Reasoning Ablation Study.

Computes performance across 4 conditions in a 2x2 grid:
- Rows: Reasoning (off/on)
- Columns: Prompt type (vanilla/pt)

Visualizes results with matplotlib and seaborn.
"""

import json
import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import sys
import os

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import hydra
from omegaconf import DictConfig
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np

from llm_query.utils import mkdir_p

# Configure matplotlib for academic paper style
plt.rcParams.update({
    # Font settings
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    
    # Figure settings
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    
    # Line and edge settings
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.0,
    
    # Remove top and right spines for cleaner look
    'axes.spines.top': False,
    'axes.spines.right': False,
    
    # PDF settings
    'pdf.fonttype': 42,  # TrueType fonts for better compatibility
    'ps.fonttype': 42,
})

sns.set_context("paper", font_scale=1.1)
sns.set_style("ticks")

def load_model_results(file_path: str) -> List[Dict[str, Any]]:
    """
    Load model predictions from JSONL file.
    
    Args:
        file_path: Path to model output JSONL file
    
    Returns:
        List of prediction dictionaries
    """
    predictions = []
    with open(file_path, 'r') as f:
        for line in f:
            predictions.append(json.loads(line))
    return predictions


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


def extract_predictions_and_labels(results: List[Dict[str, Any]]) -> tuple[List[int], List[int]]:
    """
    Extract predictions and ground truth from model results.
    
    Args:
        results: List of prediction dictionaries
    
    Returns:
        Tuple of (predictions, ground_truth)
    """
    predictions = []
    ground_truth = []
    
    for result in results:
        predictions.append(result["prediction"])
        ground_truth.append(result["ground_truth"])
    
    return predictions, ground_truth


def evaluate_config(config: DictConfig) -> Dict[str, Any]:
    """
    Evaluate all 4 conditions for a single configuration.
    
    Args:
        config: Configuration with dataset, dir, and 4 file paths
    
    Returns:
        Dictionary with metrics for all 4 conditions
    """
    print(f"\n{'='*60}")
    print(f"Evaluating: {config.name}")
    print(f"Dataset: {config.dataset}")
    print(f"Directory: {config.dir}")
    print(f"{'='*60}\n")
    
    results = {
        "name": config.name,
        "dataset": config.dataset,
        "conditions": {}
    }
    
    # Define the 4 conditions
    conditions = {
        "vanilla_no_reasoning": {
            "file": config.vanilla_prompt,
            "label": "Vanilla\n(No Reasoning)",
            "position": (0, 0)  # top-left
        },
        "pt_no_reasoning": {
            "file": config.pt_prompt,
            "label": "PT\n(No Reasoning)",
            "position": (0, 1)  # top-right
        },
        "vanilla_reasoning": {
            "file": config.reasoning_vanilla_prompt,
            "label": "Vanilla\n(Reasoning)",
            "position": (1, 0)  # bottom-left
        },
        "pt_reasoning": {
            "file": config.reasoning_pt_prompt,
            "label": "PT\n(Reasoning)",
            "position": (1, 1)  # bottom-right
        }
    }
    
    # Evaluate each condition
    for condition_name, condition_info in conditions.items():
        file_path = Path(config.dir) / condition_info["file"]
        
        if not file_path.exists():
            print(f"⚠ Warning: File not found: {file_path}")
            results["conditions"][condition_name] = {
                "error": "File not found",
                "metrics": None,
                "label": condition_info["label"],
                "position": condition_info["position"]
            }
            continue
        
        print(f"Loading: {condition_info['label'].replace(chr(10), ' ')}")
        print(f"  File: {file_path.name}")
        
        # Load results
        model_results = load_model_results(str(file_path))
        predictions, ground_truth = extract_predictions_and_labels(model_results)
        
        # Compute metrics
        metrics = compute_metrics(predictions, ground_truth)
        
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print()
        
        results["conditions"][condition_name] = {
            "metrics": metrics,
            "num_samples": len(predictions),
            "label": condition_info["label"],
            "position": condition_info["position"]
        }
    
    return results


def plot_ablation_grid(all_results: List[Dict[str, Any]], output_dir: str, metric: str = "f1"):
    """
    Create a 2x2 grid visualization of ablation study results.
    Professional academic paper style.
    
    Args:
        all_results: List of result dictionaries from all configs
        output_dir: Directory to save plots
        metric: Metric to visualize (accuracy, precision, recall, f1)
    """
    # Academic color palette - blue sequential for clean look
    cmap = sns.color_palette("Blues", as_cmap=True)
    
    for result in all_results:
        config_name = result["name"]
        dataset_name = result["dataset"]
        
        # Single column figure size (3.5 inches typical for single column)
        fig, ax = plt.subplots(figsize=(4.0, 3.5))
        
        # Prepare data for 2x2 grid
        grid_data = np.zeros((2, 2))
        
        for condition_name, condition_data in result["conditions"].items():
            if condition_data.get("metrics") is None:
                continue
            
            metrics = condition_data["metrics"]
            position = condition_data["position"]
            row, col = position
            grid_data[row, col] = metrics[metric]
        
        # Create heatmap with cleaner academic style
        sns.heatmap(
            grid_data,
            annot=True,
            fmt=".3f",
            cmap=cmap,
            vmin=0.5,  # Adjusted for better contrast in typical score range
            vmax=1.0,
            cbar_kws={
                "label": f"{metric.upper()} Score",
                "shrink": 0.8,
                "aspect": 20,
            },
            linewidths=1,
            linecolor='white',
            square=True,
            ax=ax,
            annot_kws={"size": 11}
        )
        
        # Set axis labels
        ax.set_xlabel("Prompt Type")
        ax.set_ylabel("Reasoning")
        
        # Set tick labels
        ax.set_xticklabels(['Vanilla', 'PT-Based'], ha='center')
        ax.set_yticklabels(['Off', 'On'], rotation=0, va='center')
        
        # Move x-axis labels to top
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        
        plt.tight_layout()
        
        # Save plot
        output_file = Path(output_dir) / f"ablation_grid_{config_name}_{metric}.pdf"
        mkdir_p(Path(output_dir))
        plt.savefig(output_file, format='pdf', bbox_inches='tight')
        print(f"✓ Saved plot: {output_file}")
        
        plt.close()


def plot_comparison_across_datasets(all_results: List[Dict[str, Any]], output_dir: str):
    """
    Create comparison plots across all datasets.
    Professional academic paper style with grayscale-friendly patterns.
    
    Args:
        all_results: List of result dictionaries from all configs
        output_dir: Directory to save plots
    """
    # Prepare data for comparison
    datasets = []
    conditions_data = {
        "vanilla_no_reasoning": [],
        "pt_no_reasoning": [],
        "vanilla_reasoning": [],
        "pt_reasoning": []
    }
    
    for result in all_results:
        # Skip configs where all conditions have missing files
        valid_conditions = sum(1 for cond_data in result["conditions"].values() 
                              if cond_data.get("metrics") is not None)
        if valid_conditions == 0:
            continue
        
        dataset_name = result["dataset"]
        datasets.append(dataset_name)
        
        for condition_name in conditions_data.keys():
            condition_data = result["conditions"].get(condition_name, {})
            metrics = condition_data.get("metrics")
            f1_score = metrics.get("f1", 0.0) if metrics is not None else 0.0
            conditions_data[condition_name].append(f1_score)
    
    # Check if we have any valid datasets to plot
    if not datasets:
        print("⚠ Warning: No valid datasets to plot comparison. Skipping comparison plot.")
        return
    
    # Double column figure size (7 inches typical for double column)
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    
    x = np.arange(len(datasets))
    width = 0.18
    
    # Color palette with hatching for CoT conditions
    condition_config = {
        "vanilla_no_reasoning": {
            "label": "Vanilla",
            "color": "#a6cee3",  # Light blue
            "hatch": "",
            "edgecolor": "#1f78b4"
        },
        "pt_no_reasoning": {
            "label": "PT-Based",
            "color": "#b2df8a",  # Light green
            "hatch": "",
            "edgecolor": "#33a02c"
        },
        "vanilla_reasoning": {
            "label": "Vanilla + CoT",
            "color": "#1f78b4",  # Dark blue
            "hatch": "//",
            "edgecolor": "#08519c"
        },
        "pt_reasoning": {
            "label": "PT-Based + CoT",
            "color": "#33a02c",  # Dark green
            "hatch": "//",
            "edgecolor": "#006d2c"
        }
    }
    
    bars_list = []
    for i, (condition_name, f1_scores) in enumerate(conditions_data.items()):
        offset = (i - 1.5) * width
        config = condition_config[condition_name]
        bars = ax.bar(
            x + offset, f1_scores, width,
            label=config["label"],
            color=config["color"],
            hatch=config["hatch"],
            edgecolor=config["edgecolor"],
            linewidth=0.8
        )
        bars_list.append(bars)
        
        # Add value labels on bars (smaller font for cleaner look)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f'{height:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 2),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=7,
                rotation=0
            )
    
    ax.set_xlabel('Dataset')
    ax.set_ylabel('F1 Score')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    
    # Clean legend
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=False,
        columnspacing=1.0
    )
    
    # Set y-axis limits with some padding
    ax.set_ylim(0.7, 1.02)
    
    # Add subtle grid for readability
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Clean up spines
    sns.despine(ax=ax)
    
    plt.tight_layout()
    
    output_file = Path(output_dir) / "ablation_comparison_across_datasets.pdf"
    plt.savefig(output_file, format='pdf', bbox_inches='tight')
    print(f"✓ Saved comparison plot: {output_file}")
    
    plt.close()


def save_results(all_results: List[Dict[str, Any]], output_file: str):
    """
    Save ablation study results to JSON file.
    
    Args:
        all_results: List of result dictionaries from all configs
        output_file: Path to output JSON file
    """
    output = {
        "timestamp": datetime.datetime.now().isoformat(),
        "study": "prompt_reasoning_ablation",
        "results": all_results
    }
    
    output_path = Path(output_file)
    mkdir_p(output_path.parent)
    
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_path}")


def print_summary_table(all_results: List[Dict[str, Any]]):
    """
    Print a formatted summary table of results.
    
    Args:
        all_results: List of result dictionaries from all configs
    """
    print("\n" + "="*100)
    print("PROMPT & REASONING ABLATION SUMMARY")
    print("="*100)
    
    for result in all_results:
        print(f"\nDataset: {result['dataset']} ({result['name']})")
        print("-" * 100)
        print(f"{'Condition':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print("-" * 100)
        
        condition_order = [
            ("vanilla_no_reasoning", "Vanilla (No Reasoning)"),
            ("pt_no_reasoning", "PT (No Reasoning)"),
            ("vanilla_reasoning", "Vanilla (Reasoning)"),
            ("pt_reasoning", "PT (Reasoning) ★")
        ]
        
        for condition_name, display_name in condition_order:
            condition_data = result["conditions"].get(condition_name, {})
            metrics = condition_data.get("metrics")
            
            if metrics:
                print(f"{display_name:<30} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
                      f"{metrics['recall']:<12.4f} {metrics['f1']:<12.4f}")
            else:
                print(f"{display_name:<30} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12}")
        
        print()


@hydra.main(config_path="../config/evals", config_name="prompt_reasoning_ablation", version_base=None)
def main(cfg: DictConfig):
    """
    Main entry point for prompt reasoning ablation study.
    
    Args:
        cfg: Hydra configuration
    """
    print("\n" + "="*100)
    print("PROMPT & REASONING ABLATION STUDY")
    print("="*100)
    print(f"Number of configurations: {len(cfg.configs)}")
    print("="*100)
    
    # Evaluate all configurations
    all_results = []
    for config in cfg.configs:
        result = evaluate_config(config)
        all_results.append(result)
    
    # Print summary table
    print_summary_table(all_results)
    
    # Save results
    output_dir = Path("results/evals/prompt_reasoning_ablation")
    save_results(all_results, str(output_dir / "ablation_results.json"))
    
    # Create visualizations
    print("\n" + "="*100)
    print("CREATING VISUALIZATIONS")
    print("="*100 + "\n")
    
    # Create individual grid plots for each config
    for metric in ["f1", "accuracy", "precision", "recall"]:
        plot_ablation_grid(all_results, str(output_dir), metric=metric)
    
    # Create comparison plot across datasets
    plot_comparison_across_datasets(all_results, str(output_dir))
    
    print("\n" + "="*100)
    print("ABLATION STUDY COMPLETE")
    print("="*100)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - ablation_results.json")
    print(f"  - ablation_grid_*_*.pdf (grid plots for each config and metric)")
    print(f"  - ablation_comparison_across_datasets.pdf (comparison across all datasets)")
    print()


if __name__ == "__main__":
    main()
