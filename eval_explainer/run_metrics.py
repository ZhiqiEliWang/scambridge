# run_metrics.py
import argparse
import json
import os
import numpy as np
from typing import List, Dict
import random
from alignscore import AlignScore
from bert_score import score as bert_score

# Mapping: concise labels except Phantom Riches & Social Proof
CUE_MAP = {
    "Authority and Impersonation": "Authority",
    "Consistency": "Consistency",
    "Fear and Intimidation": "Fear",
    "Liking": "Liking",
    "Phantom Riches": "Phantom Riches",   # KEEP full
    "Pretext and Trust": "Pretext",
    "Reciprocity": "Reciprocity",
    "Social Proof": "Social Proof",       # KEEP full
    "Urgency and Scarcity": "Urgency",
}

def print_comparison_table(all_results: Dict[str, Dict], metrics: List[str] = None):
    """
    Print a comparison table across all methods.
    
    Args:
        all_results: Dict mapping method name to evaluation results
        metrics: List of metrics to compare (default: all)
    """
    if metrics is None:
        metrics = ["alignscore", "bertscore"]
    
    methods = list(all_results.keys())
    
    print("\n" + "="*80)
    print("COMPARISON TABLE")
    print("="*80)
    
    # Header
    header = f"{'Metric':<20}"
    for method in methods:
        header += f"{method:>15}"
    print(header)
    print("-"*80)
    
    # Rows
    for metric in metrics:
        row = f"{metric:<20}"
        for method in methods:
            if metric in all_results[method]:
                mean = all_results[method][metric]["mean"]
                row += f"{mean:>15.4f}"
            else:
                row += f"{'N/A':>15}"
        print(row)
    
    print("="*80)
    
    # Delta from baseline (template)
    if "Template" in methods and len(methods) > 1:
        print("\nDelta from Template baseline:")
        print("-"*80)
        for metric in metrics:
            row = f"{metric:<20}"
            baseline_val = all_results["Template"][metric]["mean"] if metric in all_results["Template"] else None
            for method in methods:
                if method == "Template":
                    row += f"{'(base)':>15}"
                elif metric in all_results[method] and baseline_val is not None:
                    delta = all_results[method][metric]["mean"] - baseline_val
                    row += f"{delta:>+15.4f}"
                else:
                    row += f"{'N/A':>15}"
            print(row)
        print("="*80)

# ============================================================
# 1. AlignScore (Faithfulness)
# ============================================================

def compute_alignscore(
    generated_explanations: List[str],
    detector_outputs: List[Dict],
    device: str = "cuda"
) -> Dict:
    """
    Compute faithfulness of explanations to detector output.
    """
    # Format detector outputs as premises
    premises = []
    for det_out in detector_outputs:
        premises.append(f"thinking: {det_out['thinking']}\n ")
    
    scorer = AlignScore(
        model='roberta-large',
        batch_size=32,
        device=device,
        ckpt_path='/data/huggingface_cache/AlignScore-large.ckpt',
        evaluation_mode='nli_sp'
    )
    scores = scorer.score(contexts=premises, claims=generated_explanations)
    
    return {
        "name": "AlignScore",
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "scores": scores,
    }



# ============================================================
# 2. BERTScore (Semantic Similarity)
# ============================================================

def compute_bertscore(
    generated_explanations: List[str],
    gold_explanations: List[str],
    device: str = "cuda"
) -> Dict:
    """
    Compute BERTScore for semantic similarity to gold explanations.
    
    BERTScore (Zhang et al., ICLR 2020) computes token-level similarity
    using contextual BERT embeddings.
    
    Returns:
        Precision, Recall, F1 scores
    """
    print("Computing BERTScore...")
    P, R, F1 = bert_score(
        generated_explanations, 
        gold_explanations, 
        lang="en",
        device=device,
        verbose=True,
        rescale_with_baseline=True
    )
    
    return {
        "name": "BERTScore",
        "mean": float(F1.mean()),
        "std": float(F1.std()),
        "scores": F1.tolist(),
        "precision_mean": float(P.mean()),
        "precision_std": float(P.std()),
        "recall_mean": float(R.mean()),
        "recall_std": float(R.std()),
        "note": "F1 score (higher is better)"
    }


# ============================================================
# Combined Evaluation Function
# ============================================================

def evaluate_explainer(
    generated_explanations: List[str],
    gold_explanations: List[str],
    detector_outputs: List[Dict],
    device: str = "cuda",
    output_file: str = None
) -> Dict:
    """
    Run all three evaluation metrics.
    
    Args:
        generated_explanations: List of model-generated explanations
        gold_explanations: List of gold standard explanations from user study
        detector_outputs: List of detector output dicts (with raw_output, thinking)
        device: cuda or cpu
        output_file: Optional path to save results
        
    Returns:
        Dictionary with all metric results
    """
    results = {}
    
    # 1. AlignScore (Faithfulness via NLI)
    print("\n" + "="*50)
    print("1/2: Computing AlignScore (Faithfulness)")
    print("="*50)
    results["alignscore"] = compute_alignscore(
        generated_explanations, detector_outputs, device
    )
    print(f"    Mean: {results['alignscore']['mean']:.4f} ± {results['alignscore']['std']:.4f}")
    
    # 2. BERTScore (Semantic similarity to gold)
    print("\n" + "="*50)
    print("2/2: Computing BERTScore")
    print("="*50)
    results["bertscore"] = compute_bertscore(
        generated_explanations, gold_explanations, device
    )
    print(f"    Mean: {results['bertscore']['mean']:.4f} ± {results['bertscore']['std']:.4f}")
    print(f"    Precision: {results['bertscore']['precision_mean']:.4f} ± {results['bertscore']['precision_std']:.4f}")
    print(f"    Recall: {results['bertscore']['recall_mean']:.4f} ± {results['bertscore']['recall_std']:.4f}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Metric':<25} {'Mean':>10} {'Std':>10}")
    print("-"*50)
    for name, res in results.items():
        print(f"{res['name']:<25} {res['mean']:>10.4f} {res['std']:>10.4f}")
    
    # Save if requested
    if output_file:
        # Convert scores to lists for JSON serialization
        save_results = {}
        for k, v in results.items():
            save_results[k] = {
                key: (val if not isinstance(val, np.ndarray) else val.tolist())
                for key, val in v.items()
            }
        with open(output_file, 'w') as f:
            json.dump(save_results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    return results

# ============================================================
# Baseline Generators
# ============================================================

def generate_template_baseline(detector_outputs: List[Dict]) -> List[str]:
    """
    Template baseline: Mechanical description of detected PTs.
    
    This is a lower bound - just states facts without explanation style.
    """
    templates = []
    for det_out in detector_outputs:
        try:
            raw = det_out.get("raw_output", "{}")
            output_dict = json.loads(raw) if isinstance(raw, str) else raw
            pts = [k for k, v in output_dict.get("features", {}).items() if v]
            classification = "scam" if output_dict.get("scam", 0) else "legitimate"
            
            if pts:
                pt_list = ", ".join([CUE_MAP[pt] for pt in pts[:3]])  # Limit to 3 PTs as the gold answer is limited to 3 PTs
                template = f"This message is classified as {classification}. It uses {pt_list} techniques commonly found in manipulative messages."
            else:
                template = f"This message is classified as {classification}. No specific manipulation techniques were identified."
            templates.append(template)
        except:
            templates.append("Unable to generate explanation for this message.")
    return templates


def generate_random_baseline(gold_explanations: List[str], seed: int = 42) -> List[str]:
    """
    Random baseline: Shuffled gold explanations with NO fixed points.
    
    """
        
    random.seed(seed)
    shuffled = gold_explanations.copy()
    
    while True:
        random.shuffle(shuffled)
        
        has_match = False
        for i in range(len(gold_explanations)):
            if shuffled[i] == gold_explanations[i]:
                has_match = True
                break
        
        if not has_match:
            break
            
    return shuffled

def load_jsonl(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    # Sort by idx to ensure alignment if using id-based saving
    # data.sort(key=lambda x: x.get('idx', 0)) 
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Note: detector_model arg is mostly for naming consistency here, or loading specific output file
    parser.add_argument("--detector_model", type=str, default="ollama/gpt-oss:120b")
    parser.add_argument("--good_answer_file", type=str, default="user_study/scam_ham_200_explanations_gpt-5.jsonl")
    parser.add_argument("--output_dir", type=str, default="results/evals/explainer_eval")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval_baselines", action="store_true")
    parser.add_argument("--eval_zeroshot", action="store_true")
    args = parser.parse_args()

    # 1. Load Ground Truth
    with open(args.good_answer_file, "r") as f:
        good_answers = [json.loads(line) for line in f]
    good_answers_explanations = [g["explanation"] for g in good_answers]

    # 2. Load Detector Outputs (Generated in Step 1)
    det_file = f"{args.output_dir}/{args.detector_model.replace('/', '_').replace(':', '_')}_detector_output.jsonl"
    if not os.path.exists(det_file):
        raise FileNotFoundError(f"Detector output not found at {det_file}. Run generation first.")
    
    # Simple loader assuming order is preserved or you implement idx matching
    with open(det_file, 'r') as f:
        detector_outputs = [json.loads(line) for line in f]

    # 3. Load Fine-Tuned Explanations (Generated in Step 1)
    exp_file = os.path.join(args.output_dir, "explanations.jsonl")
    explanations = load_jsonl(exp_file)
    explanations_for_eval = [e["explanation"] for e in explanations]

    all_results = {}

    # 4. Evaluate Fine-Tuned
    print("Evaluating Fine-Tuned...")
    all_results["Fine-tuned"] = evaluate_explainer(
        explanations_for_eval, good_answers_explanations, detector_outputs, 
        args.device, os.path.join(args.output_dir, "explainer_eval_results.json")
    )

    # 5. Evaluate Baselines
    if args.eval_baselines:
        # Zero-shot (Loaded from file generated in Step 1)
        if args.eval_zeroshot:
            zs_file = os.path.join(args.output_dir, "baseline_zeroshot_explanations.jsonl")
            if os.path.exists(zs_file):
                zs_data = load_jsonl(zs_file)
                # Ensure sorted/aligned
                zs_list = [entry["explanation"] for entry in zs_data]
                
                print("Evaluating Zero-shot...")
                all_results["Zero-shot"] = evaluate_explainer(
                    zs_list, good_answers_explanations, detector_outputs,
                    args.device, os.path.join(args.output_dir, "baseline_zeroshot_results.json")
                )
            else:
                print("Zero-shot file not found. Skipping.")

        # Template & Random (Generated here on the fly as they are pure python)
        print("Evaluating Template...")
        template_explanations = generate_template_baseline(detector_outputs)
        all_results["Template"] = evaluate_explainer(
            template_explanations, good_answers_explanations, detector_outputs,
            args.device, os.path.join(args.output_dir, "baseline_template_results.json")
        )

        print("Evaluating Random...")
        random_explanations = generate_random_baseline(good_answers_explanations)
        all_results["Random"] = evaluate_explainer(
            random_explanations, good_answers_explanations, detector_outputs,
            args.device, os.path.join(args.output_dir, "baseline_random_results.json")
        )
        # ============================================================
        # Diagnostic: Print sample comparisons
        # ============================================================
        print("\n" + "="*80)
        print("DIAGNOSTIC: Sample Comparisons")
        print("="*80)
        
        for i in range(5):  # First 5 samples
            print(f"\n{'='*60}")
            print(f"Sample {i}")
            print(f"{'='*60}")
            
            print(f"\n[GOLD] (len={len(good_answers_explanations[i])}):")
            print(good_answers_explanations[i])
            
            print(f"\n[FINE-TUNED] (len={len(explanations_for_eval[i])}):")
            print(explanations_for_eval[i])
            
            print(f"\n[TEMPLATE] (len={len(template_explanations[i])}):")
            print(template_explanations[i])
            
            print(f"\n[SCORES]")
            print(f"  AlignScore:    fine-tuned={all_results['Fine-tuned']['alignscore']['scores'][i]:.3f}, "
                  f"template={all_results['Template']['alignscore']['scores'][i]:.3f}")
            print(f"  BERTScore:     fine-tuned={all_results['Fine-tuned']['bertscore']['scores'][i]:.3f}, "
                  f"template={all_results['Template']['bertscore']['scores'][i]:.3f}")
        
        # Length statistics
        print("\n" + "="*80)
        print("LENGTH STATISTICS")
        print("="*80)
        gold_lens = [len(e) for e in good_answers_explanations]
        ft_lens = [len(e) for e in explanations_for_eval]
        tpl_lens = [len(e) for e in template_explanations]
        
        print(f"Gold:       mean={np.mean(gold_lens):.1f}, std={np.std(gold_lens):.1f}, min={min(gold_lens)}, max={max(gold_lens)}")
        print(f"Fine-tuned: mean={np.mean(ft_lens):.1f}, std={np.std(ft_lens):.1f}, min={min(ft_lens)}, max={max(ft_lens)}")
        print(f"Template:   mean={np.mean(tpl_lens):.1f}, std={np.std(tpl_lens):.1f}, min={min(tpl_lens)}, max={max(tpl_lens)}")

        print_comparison_table(all_results)