import os
import sys
import json
import argparse
from typing import List, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt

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
    attn = np.asarray(attn, dtype=np.float64)
    if attn.size > 0 and float(attn.sum()) > 0.0:
        attn = attn / (attn.sum() + 1e-8)
    else:
        attn = np.zeros(len(tokens), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(min(20, 0.35 * len(tokens) + 4), 2))
    ax.axis('off')

    cmap = plt.get_cmap('Reds')
    max_attn = float(attn.max()) if attn.size > 0 else 1.0
    x = 0.0
    for tok, a in zip(tokens, attn):
        color = cmap(a / (max_attn + 1e-8)) if max_attn > 0 else (1, 1, 1, 1)
        ax.text(
            x,
            0.5,
            tok.replace("##", ""),
            fontsize=12,
            bbox=dict(facecolor=color, edgecolor='none', pad=1.5),
        )
        x += max(0.2, 0.012 * max(6, len(tok)))

    if title:
        plt.title(title)
    plt.savefig(output_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def plot_feature_heatmap(
    sentences: List[str],
    features: List[str],
    scores: np.ndarray,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(
        figsize=(min(16, 0.7 * len(features) + 4), min(10, 0.6 * len(sentences) + 2))
    )
    im = ax.imshow(scores, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels([f"{i}:{f}" for i, f in enumerate(features)], rotation=45, ha='right')
    ax.set_yticks(range(len(sentences)))
    ax.set_yticklabels([s[:70] + ("..." if len(s) > 70 else "") for s in sentences])
    ax.set_xlabel("Features")
    ax.set_ylabel("Sentences")
    ax.set_title("Zero-shot feature scores per sentence")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="score")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=160)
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
    attn_png_path = os.path.join(out_dir, "token_attentions.png")
    title = f"Prediction: {pred_name} (p_scam={probs[1]:.3f})"
    visualize_token_attentions(tokens, (cls_attn if cls_attn is not None else np.zeros(len(tokens))), attn_png_path, title)
    print("Saved:", attn_png_path)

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
    heatmap_path = os.path.join(out_dir, "feature_heatmap.png")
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


