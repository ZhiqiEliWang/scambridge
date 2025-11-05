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


DEFAULT_MODEL_PATH = "outputs/scam_classifier_llm_annotated_rationale_ucisms_mse"
# DEFAULT_MODEL_PATH = "outputs/scam_classifier_llm_annotated_rationale_psyscam_keyword_pt"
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
    Visualize token attentions as naturally flowing highlighted text.
    """
    # Normalize attention
    attn = np.asarray(attn, dtype=np.float64)
    if attn.size > 0 and float(attn.sum()) > 0.0:
        attn = attn / (attn.sum() + 1e-8)
    else:
        attn = np.zeros(len(tokens), dtype=np.float64)
    
    # Merge subword tokens into words
    words = []
    word_attentions = []
    current_word = ""
    current_attn = 0.0
    
    for tok, a in zip(tokens, attn):
        clean_tok = tok.replace("##", "")
        if tok.startswith("##"):
            current_word += clean_tok
            current_attn = max(current_attn, a)
        else:
            if current_word:
                words.append(current_word)
                word_attentions.append(current_attn)
            current_word = clean_tok
            current_attn = a
    
    if current_word:
        words.append(current_word)
        word_attentions.append(current_attn)
    
    word_attentions = np.array(word_attentions)
    max_attn = word_attentions.max() if len(word_attentions) > 0 else 1.0
    
    # Create figure
    fig = plt.figure(figsize=(14, 8))
    
    # Add colorbar at the top
    cbar_ax = fig.add_axes([0.15, 0.92, 0.7, 0.02])
    cmap = plt.get_cmap('YlOrRd')
    norm = plt.Normalize(vmin=0, vmax=max_attn)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=cbar_ax, orientation='horizontal')
    cb.set_label('Attention Weight', fontsize=11)
    
    # Main text area
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.82])
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Layout parameters
    x, y = 0.02, 0.95
    line_height = 0.08
    word_spacing = 0.008
    
    for word, att in zip(words, word_attentions):
        # Estimate word width
        word_width = len(word) * 0.011 + 0.015
        
        # Wrap to next line if needed
        if x + word_width > 0.98:
            x = 0.02
            y -= line_height
            
            # Check if we need more vertical space
            if y < 0.05:
                break
        
        # Color based on attention
        color = cmap(att / (max_attn + 1e-8)) if max_attn > 0 else (1, 1, 1)
        
        # Draw word
        ax.text(x, y, word,
                fontsize=12,
                bbox=dict(
                    facecolor=color,
                    edgecolor='none',
                    alpha=0.85,
                    pad=3,
                    boxstyle='round,pad=0.3'
                ),
                ha='left',
                va='top')
        
        x += word_width + word_spacing
    
    # Add title
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    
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
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    device = pick_device()
    print("Using device:", device)

    print("Loading tokenizer from:", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Loading model from:", model_path)
    model = ScamClassifier.from_pretrained(model_path, device=device, attribution_type="top_layer_attn")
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
    


def parse_args() -> argparse.Namespace:
    default_text = """Sign up to get a free $500 bonus, click the link below: https://www.google.com"""
    # default_text = """Congrats! 1 year special cinema pass for 2 is yours. call 09061209465 now! C Suprman V, Matrix3, StarWars3, etc all 4 FREE! bx420-ip4-5we. 150pm. Dont miss out! """
    # default_text = """[ client name ], this is emma from your financial advising team. following up on our meeting, i ' ve prepared the investment portfolio options we discussed. is now a good time for a quick call to go over them?"""
    p = argparse.ArgumentParser(description="Scam classifier evaluation and rationale visualization")
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--text", type=str, default=default_text, help="Input text to analyze")
    src.add_argument("--text-file", type=str, help="Path to a text file to analyze")
    p.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="Path to saved classifier model directory")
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
    )


if __name__ == "__main__":
    main()


