#!/usr/bin/env python3
"""
Sample random entries from bbb_2020_2025.jsonl file.
"""

import json
import random
import argparse
from pathlib import Path


def sample_bbb_data(jsonl_file: str, output_file: str, num_sample: int, seed: int = 0):
    """
    Randomly sample entries from a JSONL file and save to output file.
    
    Args:
        jsonl_file: Path to the input JSONL file
        output_file: Path to the output JSONL file
        num_sample: Number of samples to extract
        seed: Random seed for reproducibility (default: 0)
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Load all entries from JSONL file
    print(f"Loading entries from {jsonl_file}...")
    all_entries = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                all_entries.append(json.loads(line))
    
    total_entries = len(all_entries)
    print(f"Loaded {total_entries} total entries")
    
    # Validate num_sample
    if num_sample > total_entries:
        print(f"Warning: Requested {num_sample} samples but only {total_entries} entries available.")
        print(f"Returning all {total_entries} entries.")
        num_sample = total_entries
    
    # Randomly sample entries
    print(f"Sampling {num_sample} entries with seed={seed}...")
    sampled_entries = random.sample(all_entries, num_sample)
    
    # Write sampled entries to output JSONL file
    print(f"Writing sampled entries to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in sampled_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"Successfully saved {num_sample} entries to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample random entries from bbb_2020_2025.jsonl")
    parser.add_argument(
        "--num_sample",
        type=int,
        required=True,
        help="Number of samples to randomly select"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="bbb_2020_2025.jsonl",
        help="Input JSONL file path (default: bbb_2020_2025.jsonl)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL file path (default: bbb_2020_2025_sample_{num_sample}.jsonl)"
    )
    
    args = parser.parse_args()
    
    # Get the directory of this script to resolve relative paths
    script_dir = Path(__file__).parent
    input_file = script_dir / args.input
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    # Generate output filename if not provided
    if args.output is None:
        output_file = script_dir / f"bbb_2020_2025_sample_{args.num_sample}.jsonl"
    else:
        output_file = Path(args.output)
    
    sample_bbb_data(str(input_file), str(output_file), args.num_sample, args.seed)

