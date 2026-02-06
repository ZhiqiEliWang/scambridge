#!/usr/bin/env python3
"""
Sample 30 examples for human annotation of explainer quality.
Outputs CSV with message, detector output, and generated explanation.
"""

import argparse
import json
import csv
import random
import os
from typing import List, Dict

# Mapping: concise labels except Phantom Riches & Social Proof
CUE_MAP = {
    "Authority and Impersonation": "Authority",
    "Consistency": "Consistency",
    "Fear and Intimidation": "Fear",
    "Liking": "Liking",
    "Phantom Riches": "Phantom Riches",
    "Pretext and Trust": "Pretext",
    "Reciprocity": "Reciprocity",
    "Social Proof": "Social Proof",
    "Urgency and Scarcity": "Urgency",
}

def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL file into list of dicts."""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def get_detector_output_message(detector_output: Dict) -> str:
    """Extract the detector's reasoning/thinking message."""
    # First try to get the 'thinking' field which contains the reasoning
    thinking = detector_output.get("thinking", "")
    if thinking:
        return thinking
    
    # Fallback: try to get from raw_output if thinking not present
    raw = detector_output.get("raw_output", "{}")
    output_dict = json.loads(raw) if isinstance(raw, str) else raw
    thinking = output_dict.get("thinking", "")
    
    return thinking if thinking else "No detector output available"

def get_detector_label(detector_output: Dict) -> str:
    """Extract detector classification label."""
    raw = detector_output.get("raw_output", "{}")
    output_dict = json.loads(raw) if isinstance(raw, str) else raw
    return "Scam" if output_dict.get("scam", 0) else "Legitimate"

def sample_examples(
    messages: List[str],
    detector_outputs: List[Dict],
    explanations: List[str],
    sample_size: int = 30,
    seed: int = 42
) -> List[Dict]:
    """
    Sample examples for annotation.
    
    Args:
        messages: List of input messages
        detector_outputs: List of detector output dicts
        explanations: List of generated explanations
        sample_size: Number of examples to sample
        seed: Random seed for reproducibility
        
    Returns:
        List of sampled example dicts
    """
    random.seed(seed)
    
    # Get total number of examples
    n = len(messages)
    if n < sample_size:
        print(f"Warning: Only {n} examples available, sampling all of them.")
        sample_size = n
    
    # Sample indices
    indices = random.sample(range(n), sample_size)
    indices.sort()  # Sort for easier tracking
    
    # Build sample list
    samples = []
    for idx in indices:
        samples.append({
            "ID": idx,
            "Message": messages[idx],
            "Detector Output": get_detector_output_message(detector_outputs[idx]),
            "Detector Label": get_detector_label(detector_outputs[idx]),
            "Generated Explanation": explanations[idx],
            # Empty fields for annotators
            "A1: Faithful": "",
            "A1: Faith Error": "",
            "A1: Style OK": "",
            "A1: Style Error": "",
            "A1: Notes": "",
            "A2: Faithful": "",
            "A2: Faith Error": "",
            "A2: Style OK": "",
            "A2: Style Error": "",
            "A2: Notes": "",
            "Agreement?": "",
            "Final Faithful": "",
            "Final Style": "",
            "Resolution Notes": "",
        })
    
    return samples

def main():
    parser = argparse.ArgumentParser(
        description="Sample examples for human annotation of explainer quality"
    )
    parser.add_argument(
        "--detector_model", 
        type=str, 
        default="ollama/gpt-oss:120b",
        help="Detector model name (for file path)"
    )
    parser.add_argument(
        "--good_answer_file", 
        type=str, 
        default="user_study/scam_ham_200_explanations_gpt-5.jsonl",
        help="Path to ground truth explanations (contains messages)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="results/evals/explainer_eval",
        help="Directory with detector outputs and generated explanations"
    )
    parser.add_argument(
        "--sample_size", 
        type=int, 
        default=30,
        help="Number of examples to sample"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--output_csv", 
        type=str, 
        default=None,
        help="Output CSV file path (default: annotation_samples.csv in output_dir)"
    )
    args = parser.parse_args()
    
    # Set output path
    if args.output_csv is None:
        args.output_csv = os.path.join(args.output_dir, "annotation_samples.csv")
    
    print("="*80)
    print("SAMPLING EXAMPLES FOR ANNOTATION")
    print("="*80)
    
    # 1. Load messages from good answers file
    print(f"\nLoading messages from: {args.good_answer_file}")
    good_answers = load_jsonl(args.good_answer_file)
    messages = [g.get("message", g.get("text", "")) for g in good_answers]
    print(f"  Loaded {len(messages)} messages")
    
    # 2. Load detector outputs
    det_file = f"{args.output_dir}/{args.detector_model.replace('/', '_').replace(':', '_')}_detector_output.jsonl"
    print(f"\nLoading detector outputs from: {det_file}")
    if not os.path.exists(det_file):
        raise FileNotFoundError(f"Detector output not found at {det_file}")
    detector_outputs = load_jsonl(det_file)
    print(f"  Loaded {len(detector_outputs)} detector outputs")
    
    # 3. Load generated explanations
    exp_file = os.path.join(args.output_dir, "explanations.jsonl")
    print(f"\nLoading explanations from: {exp_file}")
    if not os.path.exists(exp_file):
        raise FileNotFoundError(f"Explanations not found at {exp_file}")
    explanations_data = load_jsonl(exp_file)
    explanations = [e["explanation"] for e in explanations_data]
    print(f"  Loaded {len(explanations)} explanations")
    
    # 4. Verify alignment
    if not (len(messages) == len(detector_outputs) == len(explanations)):
        raise ValueError(
            f"Data length mismatch: messages={len(messages)}, "
            f"detector_outputs={len(detector_outputs)}, "
            f"explanations={len(explanations)}"
        )
    
    # 5. Sample examples
    print(f"\nSampling {args.sample_size} examples (seed={args.seed})...")
    samples = sample_examples(
        messages, detector_outputs, explanations, 
        args.sample_size, args.seed
    )
    print(f"  Sampled {len(samples)} examples")
    print(f"  Sample IDs: {[s['ID'] for s in samples[:10]]}{'...' if len(samples) > 10 else ''}")
    
    # 6. Write to CSV
    print(f"\nWriting to CSV: {args.output_csv}")
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    fieldnames = [
        "ID", "Message", "Detector Output", "Detector Label", "Generated Explanation",
        "A1: Faithful", "A1: Faith Error", "A1: Style OK", "A1: Style Error", "A1: Notes",
        "A2: Faithful", "A2: Faith Error", "A2: Style OK", "A2: Style Error", "A2: Notes",
        "Agreement?", "Final Faithful", "Final Style", "Resolution Notes"
    ]
    
    with open(args.output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        writer.writerows(samples)
    
    print(f"  ✓ Wrote {len(samples)} examples")
    print("\n" + "="*80)
    print("DONE")
    print("="*80)
    print(f"\nAnnotation file ready: {args.output_csv}")
    print("\nNext steps:")
    print("  1. Share CSV with annotators")
    print("  2. Each annotator fills their columns (A1/A2)")
    print("  3. Resolve disagreements and fill Final columns")

if __name__ == "__main__":
    main()
