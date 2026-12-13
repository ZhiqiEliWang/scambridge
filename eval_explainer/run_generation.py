import argparse
import json
import os
import time
from datasets import Dataset
from omegaconf import DictConfig
from tqdm import tqdm
from pathlib import Path
from llm_query.interfaces import LLM_Interface 
from eval_detector.performance import run_model_inference 



EXPLAINER_SYSTEM_PROMPT = """You are an expert at explaining scam detection decisions. Given a message with extracted psychological cues (PTs) and a scam classification, generate a concise explanation.

Output format:
- Write 2–3 cue lines: <Cue>: "<≤3-word quote>" → <plain meaning>.
- End with one Summary sentence describing the manipulation mechanism (no advice).

Allowed cues: Authority, Fear, Urgency, Pretext, Consistency, Reciprocity, Liking, Phantom Riches, Social Proof.

Output only the explanation, no extra text."""



def check_model_completion(output_dir: str, model_name: str, total_samples: int):
    """
    Check if model is already complete or partially done by loading its JSONL file.
    """
    def get_model_output_filename(model_name: str) -> str:
        safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_").replace("/", "_")
        return f"{safe_name}.jsonl"

    def load_model_results(output_dir: str, model_name: str):
        model_file = Path(output_dir) / get_model_output_filename(model_name)
        if model_file.exists():
            sample_predictions = []
            with open(model_file, 'r') as f:
                for line in f:
                    sample_predictions.append(json.loads(line))
            return sample_predictions
        return None

    def get_completed_samples(sample_predictions, total_samples: int):
        if sample_predictions is None:
            return set()
        completed = set()
        for pred_entry in sample_predictions:
            if "sample_idx" in pred_entry:
                completed.add(pred_entry["sample_idx"])
        return completed

    sample_predictions = load_model_results(output_dir, model_name)
    
    if sample_predictions is None:
        return False, set(), None
    
    completed_samples = get_completed_samples(sample_predictions, total_samples)
    is_complete = len(completed_samples) == total_samples
    
    return is_complete, completed_samples, sample_predictions


def load_good_answer_file(good_answer_file):
    with open(good_answer_file, "r") as f:
        good_answers = [json.loads(line) for line in f]
    return good_answers


def obtain_detector_output(detector_model, messages, ground_truth, output_dir):
    """
    Obtain detector output with automatic save/resume mechanism.
    """
    model_name = f"{detector_model}_detector_output"
    
    model_cfg = DictConfig({
        "name": model_name,
        "llm": detector_model,
        "generation_schema": "scam_classification_reasoning",
        "template_name": "pt_based_analytical_classification_prompt",
        "template_params": {},
        "cache_system_prompt": True
    })
    
    dataset = Dataset.from_list([
        {"id": idx, "text": message, "labels": label} 
        for idx, (message, label) in enumerate(zip(messages, ground_truth))
    ])
    
    is_complete, completed_samples, existing_predictions = check_model_completion(
        output_dir, model_name, len(dataset)
    )
    
    if is_complete:
        print(f"✓ Detector output for '{detector_model}' already completed ({len(completed_samples)}/{len(dataset)} samples). Loading from file.")
        latencies = [p.get("latency", 0) for p in existing_predictions if p.get("latency") is not None]
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            print(f"Detector average latency: {avg_latency:.3f}s")
        return existing_predictions
    
    if completed_samples:
        print(f"Resuming detector output for '{detector_model}': {len(completed_samples)}/{len(dataset)} already completed")
        print(f"Processing {len(dataset) - len(completed_samples)} remaining samples...")
    
    inference_results = run_model_inference(
        model_cfg=model_cfg,
        dataset=dataset,
        output_dir=output_dir,
        completed_samples=completed_samples,
        existing_predictions=existing_predictions
    )
    
    print(f"Detector average latency: {inference_results['avg_latency']:.3f}s")
    return inference_results["sample_predictions"]


def explain_prediction(llm_interface, thinking, raw_output):
    user_msg = f"<think>{thinking}</think>{raw_output}"
    response = llm_interface.query(
        user_msg, EXPLAINER_SYSTEM_PROMPT, response_schema=None, cache_system_prompt=False
    )
    return response.content if response else None


def obtain_explanations(explainer_model, detector_outputs, output_dir=None):
    llm_interface = LLM_Interface(model=explainer_model, generation_schema="explainer_qwen3")
    explanations = []
    path = Path(output_dir) / 'explanations.jsonl' if output_dir else None
    if path and path.exists():
        explanations = load_explanations(output_dir)
        expected = [r['sample_idx'] for r in detector_outputs[:len(explanations)]]
        if [r['sample_idx'] for r in explanations] != expected:
            raise ValueError('Existing explanations do not match detector sample order; use a new --out directory.')
    latencies = []
    for detector_output in tqdm(detector_outputs[len(explanations):], desc="Obtaining explanations"):
        start_time = time.time()
        explanation = explain_prediction(llm_interface, detector_output["thinking"], detector_output["raw_output"])
        if not explanation:
            raise RuntimeError(f"Empty explanation for sample {detector_output['sample_idx']}")
        latency = time.time() - start_time
        latencies.append(latency)
        entry = {**detector_output, "explanation": explanation, "latency": latency}
        explanations.append(entry)
        if path:
            with path.open('a') as f:
                f.write(json.dumps(entry) + '\n')
    
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"Explainer average latency: {avg_latency:.3f}s")
    return explanations


def save_explanations(explanations, output_dir, filename="explanations.jsonl"):
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w") as f:
        for explanation in explanations:
            f.write(json.dumps(explanation) + "\n")
    print(f"Explanations saved to {filepath}")
    return explanations


def load_explanations(output_dir, filename="explanations.jsonl"):
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "r") as f:
        explanations = [json.loads(line) for line in f]
    return explanations



def generate_and_save_zeroshot(detector_outputs, output_dir, device="cuda"):
    filename = "baseline_zeroshot_explanations.jsonl"
    filepath = os.path.join(output_dir, filename)
    
    existing = {}
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                entry = json.loads(line)
                existing[entry["idx"]] = True
                
    if len(existing) == len(detector_outputs):
        print("Zero-shot baseline already generated.")
        return

    llm_interface = LLM_Interface(model="ollama/qwen3:0.6b-fp16", generation_schema="explainer_qwen3")
    
    latencies = []
    with open(filepath, 'a') as f:
        for idx, det_out in enumerate(tqdm(detector_outputs, desc="Generating zero-shot")):
            if idx in existing:
                continue
            
            user_msg = f"<think>{det_out['thinking']}</think>{det_out['raw_output']}"
            start_time = time.time()
            explanation = llm_interface.query(
                user_msg, EXPLAINER_SYSTEM_PROMPT, response_schema=None, cache_system_prompt=False
            ).content
            latency = time.time() - start_time
            latencies.append(latency)
            
            f.write(json.dumps({"idx": idx, "explanation": explanation, "latency": latency}) + "\n")
            f.flush()
    
    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        print(f"Zero-shot baseline average latency: {avg_latency:.3f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explainer_model", type=str, default="ollama/qwen3_0.6b_explainer:latest")
    parser.add_argument("--detector_model", type=str, default="ollama/gpt-oss:120b")
    parser.add_argument("--good_answer_file", type=str, default="user_study/scam_ham_200_explanations_gpt-5.jsonl")
    parser.add_argument("--output_dir", type=str, default="results/evals/explainer_eval")
    parser.add_argument("--gen_zeroshot", action="store_true", help="Generate zero-shot baseline")
    parser.add_argument('--detector_outputs', help='Use these detector predictions instead of querying the detector')
    parser.add_argument('--detector-only', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    good_answers = load_good_answer_file(args.good_answer_file)
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        good_answers = good_answers[:args.limit]
    messages, ground_truth = zip(*[(g["message"], g["scam"]) for g in good_answers])

    if args.detector_outputs:
        detector_outputs = load_good_answer_file(args.detector_outputs)[:len(good_answers)]
    else:
        detector_outputs = obtain_detector_output(args.detector_model, messages, ground_truth, args.output_dir)
    detector_outputs = sorted(detector_outputs, key=lambda r: r['sample_idx'])
    if ([r['sample_idx'] for r in detector_outputs] != list(range(len(good_answers)))
            or any(r['ground_truth'] != g['scam'] for r, g in zip(detector_outputs, good_answers))):
        raise ValueError('Detector predictions must align with gold examples in sample_idx and label')
    if args.detector_only:
        raise SystemExit(0)

    obtain_explanations(args.explainer_model, detector_outputs, args.output_dir)
    
    if args.gen_zeroshot:
        generate_and_save_zeroshot(detector_outputs, args.output_dir)

    print("Generation complete. Ready for metrics.")