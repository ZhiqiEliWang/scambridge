import os
import sys
import json
import argparse
from typing import List, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer

# Local project imports
from scam_classifier.training_classifier import ScamClassifier
from feature_extractor.extractors import ZeroShotClassifier


DEFAULT_MODEL_PATH = "outputs/scam_classifier_default"
DEFAULT_FEATURES: List[str] = [
    "Authority and Impersonation",
    "Phantom Riches",
    "Fear and Intimidation",
    "Liking",
    "Urgency and Scarcity",
    "Pretext and trust",
    "Reciprocity",
    "Consistency",
    "Social Proof",
]


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Prefer Apple Metal if available
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def visualize_token_attentions(
    tokens: List[str],
    attn: np.ndarray,
    output_path: str,
    title: Optional[str] = None,
    width: float = 12,
) -> None:
    """
    Create a natural-looking text visualization with attention-based highlighting.
    """
    # Normalize attention values
    attn = np.asarray(attn, dtype=np.float64)
    if attn.size > 0 and float(attn.sum()) > 0.0:
        attn = attn / (attn.sum() + 1e-8)
    else:
        attn = np.zeros(len(tokens), dtype=np.float64)
    
    max_attn = float(attn.max()) if attn.size > 0 else 1.0
    attn_normalized = attn / (max_attn + 1e-8) if max_attn > 0 else attn
    
    # Create figure
    fig, ax = plt.subplots(figsize=(width, 6))
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Font settings
    font_size = 11
    line_height = 0.04
    char_width = 0.0065  # approximate character width
    margin = 0.05
    
    # Color map
    cmap = plt.get_cmap('Reds')
    
    # Process tokens and create flowing text
    x, y = margin, 0.95
    max_x = 1 - margin
    
    patches = []
    
    for i, (token, att) in enumerate(zip(tokens, attn_normalized)):
        # Clean token
        text = token.replace("##", "")
        if not text.strip():
            continue
            
        # Estimate token width
        token_width = len(text) * char_width + 0.01
        
        # Check if we need to wrap to next line
        if x + token_width > max_x and x > margin:
            x = margin
            y -= line_height
        
        # Get color based on attention
        if att > 0:
            color = cmap(att)
        else:
            color = (1, 1, 1, 1)  # white for zero attention
        
        from matplotlib.patches import Rectangle
        
        # Create background rectangle for this token
        rect = Rectangle(
            (x - 0.002, y - 0.015), 
            token_width, 
            0.035,
            facecolor=color,
            edgecolor='none',
            zorder=1
        )
        patches.append(rect)
        
        # Add text
        ax.text(
            x, y, text,
            fontsize=font_size,
            ha='left',
            va='baseline',
            family='monospace',
            zorder=2
        )
        
        # Move x position for next token
        x += token_width + 0.003  # small space between tokens
    
    # Add all patches
    for patch in patches:
        ax.add_patch(patch)
    
    # Add title if provided
    if title:
        ax.text(0.5, 0.98, title, 
                fontsize=13, fontweight='bold',
                ha='center', va='top',
                transform=ax.transAxes)
    
    # Add colorbar legend
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max_attn))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='horizontal', 
                       pad=0.02, aspect=40, shrink=0.8)
    cbar.set_label('Attention Weight', fontsize=10)
    
    plt.savefig(output_path, bbox_inches="tight", dpi=300, format='pdf')
    plt.close(fig)


def plot_feature_heatmap(
    sentences: List[str],
    features: List[str],
    scores: np.ndarray,
    output_path: str,
) -> None:
    sns.set_context("paper")
    
    # Create a more compact figure
    fig_width = min(12, 0.4 * len(features) + 4)
    fig_height = min(8, 0.3 * len(sentences) + 2)
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Use seaborn heatmap for better styling
    sns.heatmap(
        scores,
        xticklabels=[f"{i}:{f}" for i, f in enumerate(features)],
        yticklabels=[s[:50] + ("..." if len(s) > 50 else "") for s in sentences],
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'Score'},
        ax=ax
    )
    
    ax.set_xlabel("Features", fontsize=10)
    ax.set_ylabel("Sentences", fontsize=10)
    ax.set_title("Zero-shot feature scores per sentence", fontsize=12, pad=20)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300, format='pdf')
    plt.close(fig)


def run(
    text: str,
    model_path: str,
    features: List[str],
    out_dir: str,
    feature_extractor: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    device = pick_device()
    print("Using device:", device)

    print("Loading tokenizer from:", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Loading model from:", model_path)
    model = ScamClassifier.from_pretrained(model_path, attribution_type="top_layer_attn")
    model.eval()
    model.to(device)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=min(512, getattr(model.config, "max_position_embeddings", 512)),
        add_special_tokens=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, return_dict=True)

    logits = outputs.logits[0].detach().cpu().numpy()
    probs = softmax_np(logits)
    pred_label = int(np.argmax(probs))
    pred_name = "scam" if pred_label == 1 else "ham"
    print("Logits:", logits)
    print("Probs :", probs)
    print("Pred  :", pred_label, f"({pred_name})")

    attentions = outputs.attentions
    cls_attn = None
    if attentions is not None and len(attentions) > 0:
        top_layer = attentions[-1][0]
        cls_attn_t = top_layer.mean(dim=0)[0]
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"][0].float().cpu()
            cls_attn_t = cls_attn_t.cpu() * mask
        cls_attn = cls_attn_t.cpu().numpy()
    else:
        print("Warning: No attentions available from the model.")

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].cpu().tolist())

    # Save raw attention tokens and scores
    attn_json_path = os.path.join(out_dir, "token_attentions.json")
    with open(attn_json_path, "w") as f:
        json.dump({"tokens": tokens, "attentions": (cls_attn.tolist() if cls_attn is not None else [])}, f, indent=2)
    print("Saved:", attn_json_path)

    # Save attention visualization
    attn_pdf_path = os.path.join(out_dir, "token_attentions.pdf")
    title = f"Prediction: {pred_name} (p_scam={probs[1]:.3f})"
    visualize_token_attentions(tokens, (cls_attn if cls_attn is not None else np.zeros(len(tokens))), attn_pdf_path, title)
    print("Saved:", attn_pdf_path)

    # Zero-shot feature analysis
    print(f"Running zero-shot feature analysis with '{feature_extractor}'...")
    extractor = ZeroShotClassifier(feature_extractor)
    zs_results = extractor.extract_features(
        text,
        features,
        aggregation=None,
        sentence_partition=True,
        verbose=False,
    )

    sentences = [s for s, _ in zs_results]
    scores_mat = np.array([sc for _, sc in zs_results], dtype=np.float64)

    # Save heatmap
    heatmap_path = os.path.join(out_dir, "feature_heatmap.pdf")
    plot_feature_heatmap(sentences, features, scores_mat, heatmap_path)
    print("Saved:", heatmap_path)

    # Save per-feature max summary
    summary_path = os.path.join(out_dir, "feature_summary.json")
    feature_max = scores_mat.max(axis=0) if scores_mat.size > 0 else np.zeros(len(features))
    with open(summary_path, "w") as f:
        json.dump({f: float(sc) for f, sc in zip(features, feature_max)}, f, indent=2)
    print("Saved:", summary_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scam classifier evaluation and rationale visualization")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Input text to analyze")
    src.add_argument("--text-file", type=str, help="Path to a text file to analyze")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="Path to saved classifier model directory")
    p.add_argument("--feature-extractor", type=str, default="models/deberta_nli_ft", help="Feature extractor model name")
    p.add_argument("--out-dir", type=str, default="results/visualize_single", help="Directory to save outputs")
    p.add_argument("--features", type=str, nargs="*", default=DEFAULT_FEATURES, help="List of feature labels for zero-shot analysis")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.text_file:
        with open(args.text_file, "r") as f:
            text = f.read()
    else:
        text = args.text

    run(
        text=text,
        model_path=args.model_path,
        features=args.features,
        out_dir=args.out_dir,
        feature_extractor=args.feature_extractor,
    )


if __name__ == "__main__":
    main()


