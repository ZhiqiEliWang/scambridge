#!/usr/bin/env python3
"""
Sample representative scam messages based on feature pattern diversity.

This script uses stratified sampling to select n representative samples from a dataset
of scam messages, ensuring coverage of common, medium-frequency, and rare feature patterns.
"""

import json
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import random
import sys


def load_messages(input_file):
    """Load messages from JSONL file."""
    messages = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            # Handle trailing commas (in case file is formatted like JSON array)
            if line.endswith(','):
                line = line[:-1]
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}", file=sys.stderr)
                print(f"Line content: {line[:200]}...", file=sys.stderr)
                raise
    return messages


def get_feature_pattern(message):
    """Convert feature dict to tuple for grouping."""
    return tuple(message['features'].values())


def group_by_pattern(messages):
    """Group messages by their feature pattern."""
    pattern_to_messages = defaultdict(list)
    for msg in messages:
        pattern = get_feature_pattern(msg)
        pattern_to_messages[pattern].append(msg)
    return pattern_to_messages


def categorize_patterns(pattern_to_messages):
    """Categorize patterns into frequency tiers: rare, medium, common."""
    pattern_counts = [(pattern, len(msgs)) for pattern, msgs in pattern_to_messages.items()]
    pattern_counts.sort(key=lambda x: x[1], reverse=True)
    
    # Define thresholds for categorization
    total_patterns = len(pattern_counts)
    rare_threshold = 5  # patterns with <= 5 occurrences
    
    common = []
    medium = []
    rare = []
    
    for pattern, count in pattern_counts:
        if count <= rare_threshold:
            rare.append((pattern, count))
        elif count <= 20:  # medium frequency
            medium.append((pattern, count))
        else:
            common.append((pattern, count))
    
    return {
        'common': common,
        'medium': medium,
        'rare': rare
    }


def sample_stratified(pattern_to_messages, n, seed=42):
    """
    Sample n messages using stratified sampling across frequency tiers.
    
    Strategy:
    1. Prioritize rare patterns (get at least one from each if possible)
    2. Sample proportionally from medium and common patterns
    3. Within each pattern, randomly select messages
    """
    random.seed(seed)
    
    # Categorize patterns by frequency
    tiers = categorize_patterns(pattern_to_messages)
    
    print(f"\nDataset Statistics:")
    print(f"  Total unique patterns: {len(pattern_to_messages)}")
    print(f"  Common patterns (>20 occurrences): {len(tiers['common'])}")
    print(f"  Medium patterns (6-20 occurrences): {len(tiers['medium'])}")
    print(f"  Rare patterns (≤5 occurrences): {len(tiers['rare'])}")
    
    samples = []
    
    # Step 1: Sample from rare patterns (prioritize diversity)
    rare_budget = min(len(tiers['rare']), max(1, int(n * 0.3)))
    for pattern, count in tiers['rare'][:rare_budget]:
        # Randomly pick one message from this pattern
        msg = random.choice(pattern_to_messages[pattern])
        samples.append(msg)
    
    print(f"\n  Sampled {len(samples)} from rare patterns")
    
    # Step 2: Sample from medium patterns
    remaining = n - len(samples)
    medium_budget = min(len(tiers['medium']), max(1, int(remaining * 0.4)))
    
    for pattern, count in tiers['medium'][:medium_budget]:
        msg = random.choice(pattern_to_messages[pattern])
        samples.append(msg)
    
    print(f"  Sampled {medium_budget} from medium patterns")
    
    # Step 3: Fill remaining with common patterns
    remaining = n - len(samples)
    if remaining > 0:
        # Sample proportionally from common patterns based on their frequency
        common_patterns = tiers['common']
        total_common_count = sum(count for _, count in common_patterns)
        
        for pattern, count in common_patterns:
            if remaining <= 0:
                break
            # Proportional allocation
            allocation = max(1, int((count / total_common_count) * remaining))
            allocation = min(allocation, count, remaining)  # Don't exceed available
            
            sampled = random.sample(pattern_to_messages[pattern], allocation)
            samples.extend(sampled)
            remaining -= allocation
        
        # If still need more, fill randomly from common patterns
        while remaining > 0 and common_patterns:
            pattern, _ = random.choice(common_patterns)
            available = pattern_to_messages[pattern]
            if available:
                msg = random.choice(available)
                if msg not in samples:  # Avoid duplicates
                    samples.append(msg)
                    remaining -= 1
    
    print(f"  Sampled {len(samples) - medium_budget - rare_budget} from common patterns")
    print(f"\nTotal samples: {len(samples)}")
    
    return samples


def save_samples(samples, output_file):
    """Save sampled messages to JSONL file."""
    with open(output_file, 'w') as f:
        for msg in samples:
            f.write(json.dumps(msg) + '\n')


def print_feature_distribution(samples):
    """Print statistics about feature distribution in samples."""
    feature_names = list(samples[0]['features'].keys())
    feature_counts = Counter()
    
    for msg in samples:
        for feat, val in msg['features'].items():
            if val == 1:
                feature_counts[feat] += 1
    
    print("\nFeature Distribution in Samples:")
    for feat in feature_names:
        count = feature_counts[feat]
        pct = (count / len(samples)) * 100
        print(f"  {feat}: {count}/{len(samples)} ({pct:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description='Sample representative scam messages based on feature pattern diversity.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s -n 50 -i data/real_world_data/clean_psyscam.jsonl -o data/samples/representative_50.jsonl
  %(prog)s -n 100 --seed 123
        """
    )
    
    parser.add_argument(
        '-n', '--num-samples',
        type=int,
        required=True,
        help='Number of representative samples to select'
    )
    parser.add_argument(
        '-i', '--input',
        type=str,
        default='data/real_world_data/clean_psyscam.jsonl',
        help='Input JSONL file (default: data/real_world_data/clean_psyscam.jsonl)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='Output JSONL file (default: auto-generated based on input and n)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed statistics'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found.", file=sys.stderr)
        sys.exit(1)
    
    # Generate output filename if not provided
    if args.output is None:
        output_dir = input_path.parent
        output_name = f"{input_path.stem}_representative_{args.num_samples}.jsonl"
        args.output = output_dir / output_name
    
    print(f"Loading messages from: {args.input}")
    messages = load_messages(args.input)
    print(f"Loaded {len(messages)} messages")
    
    if args.num_samples > len(messages):
        print(f"Warning: Requested {args.num_samples} samples but only {len(messages)} available.")
        args.num_samples = len(messages)
    
    # Group by pattern
    pattern_to_messages = group_by_pattern(messages)
    
    # Sample
    samples = sample_stratified(pattern_to_messages, args.num_samples, seed=args.seed)
    
    # Save
    print(f"\nSaving to: {args.output}")
    save_samples(samples, args.output)
    
    # Print statistics
    if args.verbose:
        print_feature_distribution(samples)
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()

