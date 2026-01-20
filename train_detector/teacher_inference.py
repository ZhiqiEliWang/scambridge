"""
Teacher inference script for generating distillation training data.
Runs LLM inference on a JSONL dataset and saves outputs compatible with 
prepare_distillation_dataset.py. Optionally post-processes into sharegpt format
for fine-tuning.
"""
import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from llm_query.interfaces import LLM_Interface
from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.utils import write_jsonl, load_done_ids, mkdir_p
from eval_detector.evaluation_prompt_templates import get_template
from train_detector.prepare_distillation_dataset import (
    load_and_convert_to_sharegpt,
    save_dataset,
    full_system_prompt
)


def load_jsonl_dataset(file_path: str) -> list:
    """
    Load JSONL dataset with flexible field names.
    
    Supports:
    - id: message identifier
    - messages/text: input text
    - scam/labels: ground truth label
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            
            # Get ID
            msg_id = entry.get("id")
            
            # Get message text (support multiple field names)
            message = entry.get("messages") or entry.get("text") or entry.get("message")
            
            # Get ground truth label (support multiple field names)
            gt = entry.get("scam")
            if gt is None:
                gt = entry.get("labels")
            if gt is None:
                gt = entry.get("label")
            
            if message is not None:
                data.append({
                    "id": msg_id,
                    "message": message,
                    "gt": int(gt) if gt is not None else None
                })
    
    return data


def run_teacher_inference(
    input_file: str,
    output_file: str,
    model: str,
    generation_schema: str,
    template_name: str,
    cache_system_prompt: bool = False
):
    """
    Run teacher model inference on dataset and save results.
    
    Args:
        input_file: Path to input JSONL dataset
        output_file: Path to output JSONL file
        model: LLM model name (e.g., 'ollama/gpt-oss:120b')
        generation_schema: Generation schema name
        template_name: Template name for prompts
        cache_system_prompt: Whether to cache system prompt
    """
    # Ensure output directory exists
    output_path = Path(output_file)
    mkdir_p(output_path.parent)
    
    # Load dataset
    print(f"Loading dataset from {input_file}...")
    dataset = load_jsonl_dataset(input_file)
    print(f"Loaded {len(dataset)} samples")
    
    # Load completed IDs for resume support
    done_ids = load_done_ids(output_file)
    if done_ids:
        print(f"Resuming: {len(done_ids)}/{len(dataset)} already completed")
    
    # Load template
    system_prompt, user_prompt_template, response_schema = get_template(template_name)
    print(f"Using template: {template_name}")
    print(f"Model: {model}")
    print(f"Generation schema: {generation_schema}")
    
    # Initialize LLM interface
    llm_interface = LLM_Interface(
        model=model,
        generation_schema=generation_schema
    )
    
    # Write metadata as first line
    if not done_ids:
        metadata = {
            "meta": True,
            "model": model,
            "generation_schema": generation_schema,
            "template_name": template_name,
            "input_file": input_file
        }
        write_jsonl(output_file, metadata)
    
    # Run inference
    error_count = 0
    success_count = len(done_ids)
    
    for entry in tqdm(dataset, desc="Teacher inference"):
        msg_id = entry["id"]
        message = entry["message"]
        gt = entry["gt"]
        
        # Skip if already completed
        if msg_id in done_ids:
            continue
        
        # Format the user prompt
        user_prompt = user_prompt_template.format(message=message)
        
        # Retry logic (up to 5 attempts)
        json_response = None
        response = None
        has_error = False
        
        for attempt in range(5):
            response = llm_interface.query(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                response_schema=response_schema,
                cache_system_prompt=cache_system_prompt
            )
            
            # Parse response
            json_response = handle_response_with_pydantic(response_schema, response.content)
            
            if "error" not in json_response:
                break
            
            if attempt == 4:
                has_error = True
                print(f"\nFailed after 5 attempts for ID {msg_id}: {json_response.get('error', 'Unknown error')}")
        
        # Extract prediction
        if json_response and "error" not in json_response:
            prediction = int(json_response["scam"])
        else:
            prediction = 0  # Default to legitimate on failure
            error_count += 1
        
        # Save result in format compatible with prepare_distillation_dataset.py
        result = {
            "id": msg_id,
            "message": message,
            "prediction_with_pt": prediction,
            "gt": gt,
            "raw_output_with_pt": response.content if response else None,
            "thinking_with_pt": response.thinking if response else None,
            "error": has_error
        }
        
        write_jsonl(output_file, result)
        success_count += 1
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Inference complete!")
    print(f"Total samples: {len(dataset)}")
    print(f"Successful: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Output saved to: {output_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run teacher model inference for distillation dataset generation"
    )
    parser.add_argument(
        "--input_file", 
        type=str, 
        required=True,
        help="Path to input JSONL dataset (with id, messages/text, scam/labels fields)"
    )
    parser.add_argument(
        "--output_file", 
        type=str, 
        required=True,
        help="Path to output JSONL file (compatible with prepare_distillation_dataset.py)"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="LLM model name (e.g., 'ollama/gpt-oss:120b', 'gemini/gemini-2.5-flash')"
    )
    parser.add_argument(
        "--generation_schema", 
        type=str, 
        required=True,
        help="Generation schema name (e.g., 'scam_classification_reasoning_qwen3')"
    )
    parser.add_argument(
        "--template_name", 
        type=str, 
        default="pt_based_analytical_classification_prompt",
        help="Template name for prompts (default: pt_based_analytical_classification_prompt)"
    )
    parser.add_argument(
        "--cache_system_prompt", 
        action="store_true",
        help="Cache system prompt for faster inference (useful for Gemini)"
    )
    
    # Post-processing arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save final distillation dataset (enables post-processing to sharegpt format)"
    )
    parser.add_argument(
        "--ds_name",
        type=str,
        default=None,
        help="Dataset name for the output (required if --output_dir is provided)"
    )
    parser.add_argument(
        "--filter_correct_only",
        action="store_true",
        default=True,
        help="Only include samples where prediction matches ground truth (default: True)"
    )
    parser.add_argument(
        "--no_filter_correct_only",
        action="store_false",
        dest="filter_correct_only",
        help="Include all samples regardless of prediction correctness"
    )
    
    args = parser.parse_args()
    
    # Run inference
    run_teacher_inference(
        input_file=args.input_file,
        output_file=args.output_file,
        model=args.model,
        generation_schema=args.generation_schema,
        template_name=args.template_name,
        cache_system_prompt=args.cache_system_prompt
    )
    
    # Post-process to sharegpt format if output_dir is provided
    if args.output_dir:
        if not args.ds_name:
            raise ValueError("--ds_name is required when --output_dir is provided")
        
        print(f"\n{'='*60}")
        print("Post-processing to sharegpt format...")
        print(f"{'='*60}")
        
        # Convert to sharegpt format (always use full_system_prompt)
        thinking_tags = ("<think>", "</think>")
        all_data, all_ids = load_and_convert_to_sharegpt(
            args.output_file,
            full_system_prompt,
            thinking_tags,
            filter_correct_only=args.filter_correct_only
        )
        
        # Save dataset (all data used for training, no split)
        output_dir = os.path.join(args.output_dir, args.ds_name)
        save_dataset(all_data, output_dir, args.ds_name)
        print(f"Saved {len(all_data)} examples to {output_dir}")
        
        # Save IDs
        ids_file = os.path.join(output_dir, "ids.json")
        with open(ids_file, 'w') as f:
            json.dump(all_ids, f, indent=2)
        print(f"Saved {len(all_ids)} IDs to {ids_file}")
        
        print(f"\n{'='*60}")
        print("Post-processing complete!")
        print(f"{'='*60}")
