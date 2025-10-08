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
) -> None:
    """
    Create a clean, document-style visualization with highlighted words.
    """
    import textwrap
    
    # Normalize
    attn = np.asarray(attn, dtype=np.float64)
    if attn.size > 0 and attn.sum() > 0:
        attn = attn / attn.sum()
    
    # Reconstruct text with attention
    text_parts = []
    attentions = []
    current_word = ""
    current_att = 0.0
    
    for tok, a in zip(tokens, attn):
        if tok in ['[CLS]', '[SEP]', '[PAD]']:
            continue
        
        clean_tok = tok.replace("##", "")
        if tok.startswith("##"):
            current_word += clean_tok
            current_att = max(current_att, a)
        else:
            if current_word:
                text_parts.append(current_word)
                attentions.append(current_att)
            current_word = clean_tok
            current_att = a
    
    if current_word:
        text_parts.append(current_word)
        attentions.append(current_att)
    
    attentions = np.array(attentions)
    max_att = attentions.max() if len(attentions) > 0 else 1.0
    
    # Create figure with better proportions
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    cmap = plt.get_cmap('RdYlBu_r')  # Red = high attention, Blue = low
    
    # Flowing text layout
    x, y = 0.03, 0.92
    max_width = 0.94
    line_spacing = 0.06
    
    for word, att in zip(text_parts, attentions):
        # Estimate width
        char_width = 0.0095
        word_width = len(word) * char_width + 0.02
        
        # New line if needed
        if x + word_width > max_width:
            x = 0.03
            y -= line_spacing
        
        # Skip if off page
        if y < 0.05:
            break
        
        # Get color
        norm_att = att / (max_att + 1e-8) if max_att > 0 else 0
        color = cmap(norm_att)
        
        # Higher attention = darker text
        text_weight = 'bold' if norm_att > 0.7 else 'normal'
        
        # Draw
        ax.text(x, y, word,
                fontsize=13,
                fontweight=text_weight,
                bbox=dict(
                    boxstyle='round,pad=0.4',
                    facecolor=color,
                    edgecolor='gray' if norm_att > 0.5 else 'lightgray',
                    alpha=0.7,
                    linewidth=0.5
                ),
                va='top',
                ha='left')
        
        x += word_width + 0.012
    
    # Add legend
    legend_y = 0.02
    legend_x = 0.03
    
    for i, (label, val) in enumerate([('Low', 0.2), ('Medium', 0.5), ('High', 0.8)]):
        color = cmap(val)
        ax.add_patch(plt.Rectangle((legend_x + i*0.12, legend_y), 0.08, 0.03,
                                   facecolor=color, edgecolor='gray', alpha=0.7))
        ax.text(legend_x + i*0.12 + 0.04, legend_y + 0.015, label,
               ha='center', va='center', fontsize=9)
    
    ax.text(legend_x - 0.01, legend_y + 0.015, 'Attention:',
           ha='right', va='center', fontsize=9, fontweight='bold')
    
    if title:
        ax.text(0.5, 0.98, title, ha='center', va='top',
               fontsize=14, fontweight='bold',
               transform=ax.transAxes)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300, format='pdf')
    plt.close()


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


