#!/usr/bin/env python3
"""
Filter reconstructed scam dataset by:
- Minimum confidence level
- Excluding TYPE -1 entries (unusable/insufficient data)
- Minimum message length 

Generates statistics comparing before and after filtering.
"""

import json
import argparse
from pathlib import Path
from collections import Counter
import pandas as pd


def load_jsonl(file_path: str) -> list[dict]:
    """Load data from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], file_path: str):
    """Save data to JSONL file."""
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n')


def get_message_length(message) -> int:
    """Calculate total message length.
    
    Args:
        message: Either a string or list of strings
        
    Returns:
        Total length of all message content
    """
    if isinstance(message, str):
        return len(message)
    elif isinstance(message, list):
        return sum(len(msg) for msg in message if isinstance(msg, str))
    return 0


def filter_by_confidence(data: list[dict], min_confidence: str, min_message_length: int = 50) -> list[dict]:
    """Filter entries by minimum confidence level, exclude TYPE -1, and filter by message length.
    
    Args:
        data: List of data entries
        min_confidence: Minimum confidence level to keep ('high', 'medium', 'low')
                       'high' keeps only high confidence
                       'medium' keeps medium and high confidence
                       'low' keeps all entries
        min_message_length: Minimum total message length (default: 50)
    
    Note: Always filters out TYPE -1 entries (unusable/insufficient data) and messages shorter than min_message_length
    """
    confidence_hierarchy = {'low': 0, 'medium': 1, 'high': 2}
    min_level = confidence_hierarchy.get(min_confidence, 2)
    
    return [
        entry for entry in data 
        if confidence_hierarchy.get(entry.get('confidence'), 0) >= min_level
        and entry.get('type') != 'TYPE -1'
        and get_message_length(entry.get('message', '')) >= min_message_length
    ]


def get_statistics(data: list[dict]) -> dict:
    """Calculate statistics for the dataset."""
    confidence_counts = Counter(entry.get('confidence') for entry in data)
    type_counts = Counter(entry.get('type') for entry in data)
    
    return {
        'total': len(data),
        'confidence': dict(confidence_counts),
        'type': dict(type_counts)
    }


def format_statistics(before_stats: dict, after_stats: dict) -> str:
    """Format comparison statistics as a string."""
    lines = []
    lines.append("=" * 60)
    lines.append("DATASET STATISTICS")
    lines.append("=" * 60)
    
    lines.append("\nTotal Entries:")
    lines.append(f"  Before filtering: {before_stats['total']:,}")
    lines.append(f"  After filtering:  {after_stats['total']:,}")
    lines.append(f"  Removed:          {before_stats['total'] - after_stats['total']:,}")
    lines.append(f"  Retention rate:   {after_stats['total']/before_stats['total']*100:.2f}%")
    
    lines.append("\nConfidence Distribution:")
    lines.append(f"  {'Level':<10} {'Before':<10} {'After':<10} {'Removed':<10}")
    lines.append(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for level in ['high', 'medium', 'low']:
        before = before_stats['confidence'].get(level, 0)
        after = after_stats['confidence'].get(level, 0)
        removed = before - after
        lines.append(f"  {level:<10} {before:<10,} {after:<10,} {removed:<10,}")
    
    lines.append("\nType Distribution:")
    lines.append(f"  {'Type':<15} {'Before':<10} {'After':<10} {'Removed':<10}")
    lines.append(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10}")
    
    # Sort types
    all_types = sorted(set(list(before_stats['type'].keys()) + list(after_stats['type'].keys())))
    for type_name in all_types:
        before = before_stats['type'].get(type_name, 0)
        after = after_stats['type'].get(type_name, 0)
        removed = before - after
        lines.append(f"  {type_name:<15} {before:<10,} {after:<10,} {removed:<10,}")
    
    lines.append("\n" + "=" * 60)
    
    return "\n".join(lines)


def print_statistics(before_stats: dict, after_stats: dict):
    """Print comparison statistics."""
    stats_text = format_statistics(before_stats, after_stats)
    print("\n" + stats_text + "\n")
    return stats_text


def main():
    parser = argparse.ArgumentParser(
        description='Filter cleaned scam dataset by minimum confidence level, exclude TYPE -1 entries, and minimum message length.'
    )
    parser.add_argument(
        '--input_path',
        type=str,
        default='results/llm_query/bbb_cleaned_gemini_2.5_flash.jsonl',
        help='Path to input JSONL file'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='data/bbb_data/bbb_unseen_reconstructed',
        help='Output directory path'
    )
    parser.add_argument(
        '--output_filename',
        type=str,
        default='bbb_unseen_reconstructed.jsonl',
        help='Output filename'
    )
    parser.add_argument(
        '--min_confidence',
        type=str,
        default='high',
        choices=['high', 'medium', 'low'],
        help='Minimum confidence level to keep (default: high). '
             'high: keep only high confidence; '
             'medium: keep medium and high; '
             'low: keep all'
    )
    parser.add_argument(
        '--min_message_length',
        type=int,
        default=50,
        help='Minimum message length to keep (default: 50 characters)'
    )
    
    args = parser.parse_args()
    
    # Construct full paths
    input_file = Path(args.input_path)
    output_file = Path(args.output_path) / args.output_filename
    
    print(f"\n🔍 Reading data from: {input_file}")
    
    # Load data
    before_data = load_jsonl(input_file)
    
    # Get statistics before filtering
    before_stats = get_statistics(before_data)
    
    # Filter data
    print(f"🔧 Filtering entries with:")
    print(f"   - Minimum confidence: {args.min_confidence}")
    print(f"   - Excluding TYPE -1")
    print(f"   - Minimum message length: {args.min_message_length} characters")
    after_data = filter_by_confidence(before_data, args.min_confidence, args.min_message_length)
    
    # Get statistics after filtering
    after_stats = get_statistics(after_data)
    
    # Print statistics and get formatted text
    stats_text = print_statistics(before_stats, after_stats)
    
    # Save statistics to file
    stats_file = Path(args.output_path) / 'filter_statistics.txt'
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(stats_text)
    print(f"📝 Statistics saved to: {stats_file}")
    
    # Save filtered data
    print(f"\n💾 Saving filtered data to: {output_file}")
    save_jsonl(after_data, output_file)
    print(f"✅ Saved {len(after_data):,} entries")
    
    print(f"\n✨ Done! Filtered dataset saved to: {output_file}\n")


if __name__ == '__main__':
    main()

