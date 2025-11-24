# This script converts model output files to sharegpt format
import argparse
import json
import os
from sklearn.model_selection import train_test_split
from llm_query.utils import mkdir_p
from llm_query.templates import ScamClassificationResponse

minimal_system_prompt = """Identify psychological techniques, then classify as scam (1) or legitimate (0).

Psychological techniques:
- Authority and Impersonation
- Phantom Riches
- Fear and Intimidation
- Liking
- Urgency and Scarcity
- Pretext and Trust
- Reciprocity
- Consistency
- Social Proof

Output: JSON with 'features' dict (PT name → snippet, empty if absent) and 'scam' (0 or 1)."""

def load_and_convert_to_sharegpt(input_file, system_prompt, 
thinking_tags=("<think>", "</think>"), filter_correct_only=True):
    """
    Load model output file and convert to sharegpt format

    Args:
        input_file: the input file to convert (jsonl file)
        system_prompt: the system prompt to use for the conversion
        thinking_tags: the tags to use for the thinking
        filter_correct_only: if True, only include correct predictions
    
    Returns:
        tuple: (list of conversation data in sharegpt format, list of ids)
    """
    print(f"Current thinking tags: {thinking_tags}\n It only works for Qwen3. \
    Refer to https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json for more information.")
    inputs = [] # the scam/ham messages
    outputs = [] # the model outputs (prediction)
    thinkings = [] # thinking traces
    ids = [] # message ids
    # read
    with open(input_file, 'r') as f:
        for line in f:
            if "meta" in line:
                continue
            line_json = json.loads(line)
            # filter out incorrect predictions
            if filter_correct_only and int(line_json["prediction_with_pt"]) != int(line_json["gt"]):
                continue
            inputs.append(line_json["message"])
            outputs.append(line_json["raw_output_with_pt"])
            thinkings.append(line_json["thinking_with_pt"])
            ids.append(line_json["id"])

    
    # create sharegpt format
    assert len(inputs) == len(outputs) == len(thinkings) == len(ids)
    all_data = []
    for i in range(len(inputs)):
        # format the assistant content with thinking tags
        assistant_content = f"{thinking_tags[0]}{thinkings[i]}{thinking_tags[1]}{outputs[i]}"
        dict_data = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Message: {inputs[i]}"},
                {"role": "assistant", "content": assistant_content}
            ],
        }
        all_data.append(dict_data)
    
    return all_data, ids


def convert_model_output_to_sharegpt(input_file, output_file, system_prompt, 
thinking_tags=("<think>", "</think>")):
    """
    Convert model output file to sharegpt format and save to file

    Args:
        input_file: the input file to convert (jsonl file)
        output_file: the output file to save the converted data (json file)
        system_prompt: the system prompt to use for the conversion
        thinking_tags: the tags to use for the thinking
    """
    all_data, _ = load_and_convert_to_sharegpt(input_file, system_prompt, thinking_tags)
    with open(output_file, 'w') as f:
        json.dump(all_data, f, indent=2)
        


def save_dataset(data, output_dir, ds_name):
    """
    Save dataset with dataset_info.json
    
    Args:
        data: list of conversation data
        output_dir: directory to save the dataset
        ds_name: name of the dataset
    """
    mkdir_p(output_dir)
    
    # write dataset_info.json
    dataset_info = {
        ds_name: {
            "file_name": "data.json",
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages"
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system"
            }
        }
    }
    with open(os.path.join(output_dir, "dataset_info.json"), 'w') as f:
        json.dump(dataset_info, f)
    
    # write data.json
    with open(os.path.join(output_dir, "data.json"), 'w') as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--ds_name", type=str, required=True)
    parser.add_argument("--test_size", type=float, required=True, 
                        help="Proportion of dataset to include in test split (0.0 to 1.0)")
    args = parser.parse_args()

    # Convert model output to sharegpt format
    thinking_tags = ("<think>", "</think>")
    all_data, all_ids = load_and_convert_to_sharegpt(
        args.input_file, 
        minimal_system_prompt, 
        thinking_tags
    )
    
    # Split into train and test (with stratification on IDs)
    train_data, test_data, train_ids, test_ids = train_test_split(
        all_data, all_ids, test_size=args.test_size, random_state=42
    )
    
    # Save train dataset
    train_ds_name = f"{args.ds_name}_train"
    train_output_dir = os.path.join(args.output_dir, train_ds_name)
    save_dataset(train_data, train_output_dir, train_ds_name)
    print(f"Saved {len(train_data)} training examples to {train_output_dir}")
    
    # Save train IDs
    train_ids_file = os.path.join(train_output_dir, "ids.json")
    with open(train_ids_file, 'w') as f:
        json.dump(train_ids, f, indent=2)
    print(f"Saved {len(train_ids)} training IDs to {train_ids_file}")
    
    # Save test dataset
    test_ds_name = f"{args.ds_name}_test"
    test_output_dir = os.path.join(args.output_dir, test_ds_name)
    save_dataset(test_data, test_output_dir, test_ds_name)
    print(f"Saved {len(test_data)} test examples to {test_output_dir}")
    
    # Save test IDs
    test_ids_file = os.path.join(test_output_dir, "ids.json")
    with open(test_ids_file, 'w') as f:
        json.dump(test_ids, f, indent=2)
    print(f"Saved {len(test_ids)} test IDs to {test_ids_file}")