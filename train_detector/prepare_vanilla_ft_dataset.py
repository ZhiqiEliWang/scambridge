"""
This script prepares the vanilla fine-tuning dataset.
Unlike teacher_inference.py, this script uses ground truth labels directly
without querying a teacher model. It applies a template and formats the 
ground truth as the model's expected output.
"""
import argparse
import json
import os
from pathlib import Path

from llm_query.utils import mkdir_p
from eval_detector.evaluation_prompt_templates import get_template
from train_detector.prepare_distillation_dataset import save_dataset
from train_detector.teacher_inference import load_jsonl_dataset


def prepare_vanilla_ft_dataset(
    input_file: str,
    output_dir: str,
    ds_name: str,
    template_name: str = "simple_classification_prompt"
):
    """
    Prepare vanilla fine-tuning dataset using ground truth labels.
    
    Args:
        input_file: Path to input JSONL dataset
        output_dir: Directory to save final dataset
        ds_name: Dataset name for output
        template_name: Template name for prompts (default: simple_classification_prompt)
    """
    # Load dataset
    print(f"Loading dataset from {input_file}...")
    dataset = load_jsonl_dataset(input_file)
    print(f"Loaded {len(dataset)} samples")
    
    # Load template
    system_prompt, user_prompt_template, response_schema = get_template(template_name)
    print(f"Using template: {template_name}")
    print(f"Response schema: {response_schema.__name__}")
    
    # Create sharegpt format conversations
    all_data = []
    all_ids = []
    skipped_count = 0
    
    for entry in dataset:
        msg_id = entry["id"]
        message = entry["message"]
        gt = entry["gt"]
        
        # Skip entries without ground truth
        if gt is None:
            skipped_count += 1
            continue
        
        # Format user prompt
        user_prompt = user_prompt_template.format(message=message)
        
        # Format ground truth as JSON according to response_schema
        # For ScamClassificationSimple, this is just {"scam": 0 or 1}
        gt_json = {"scam": int(gt)}
        assistant_content = json.dumps(gt_json)
        
        # Create conversation in sharegpt format
        conversation = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_content}
            ]
        }
        
        all_data.append(conversation)
        all_ids.append(msg_id)
    
    if skipped_count > 0:
        print(f"Skipped {skipped_count} samples without ground truth labels")
    
    # Save dataset
    output_path = os.path.join(output_dir, ds_name)
    save_dataset(all_data, output_path, ds_name)
    print(f"Saved {len(all_data)} examples to {output_path}")
    
    # Save IDs
    ids_file = os.path.join(output_path, "ids.json")
    with open(ids_file, 'w') as f:
        json.dump(all_ids, f, indent=2)
    print(f"Saved {len(all_ids)} IDs to {ids_file}")
    
    print(f"\n{'='*60}")
    print("Dataset preparation complete!")
    print(f"Total samples: {len(all_data)}")
    print(f"Output directory: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare vanilla fine-tuning dataset using ground truth labels"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to input JSONL dataset (with id, messages/text, scam/labels fields)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save final dataset"
    )
    parser.add_argument(
        "--ds_name",
        type=str,
        required=True,
        help="Dataset name for the output"
    )
    parser.add_argument(
        "--template_name",
        type=str,
        default="simple_classification_prompt",
        help="Template name for prompts (default: simple_classification_prompt)"
    )
    
    args = parser.parse_args()
    
    # Prepare dataset
    prepare_vanilla_ft_dataset(
        input_file=args.input_file,
        output_dir=args.output_dir,
        ds_name=args.ds_name,
        template_name=args.template_name
    )
