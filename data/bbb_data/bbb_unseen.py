#!/usr/bin/env python3
"""
Filter entries from bbb_2020_2025.jsonl where date_reported is after May 14, 2025.
"""

import json
import argparse
from pathlib import Path
from datetime import datetime


def filter_bbb_unseen(jsonl_file: str, output_file: str, cutoff_date: str = "May 14, 2025"):
    """
    Filter entries from a JSONL file where date_reported is after the cutoff date.
    
    Args:
        jsonl_file: Path to the input JSONL file
        output_file: Path to the output JSONL file
        cutoff_date: The cutoff date in format "Month Day, Year" (default: "May 14, 2025")
    """
    # Parse the cutoff date
    cutoff_dt = datetime.strptime(cutoff_date, "%B %d, %Y")
    print(f"Filtering entries with date_reported after {cutoff_date}...")
    
    # Load and filter entries from JSONL file
    print(f"Loading entries from {jsonl_file}...")
    filtered_entries = []
    total_entries = 0
    skipped_entries = 0
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                total_entries += 1
                entry = json.loads(line)
                
                # Parse date_reported field
                date_reported_str = entry.get('date_reported')
                if date_reported_str:
                    entry_date = datetime.strptime(date_reported_str, "%B %d, %Y")
                    
                    # Filter for dates after cutoff
                    if entry_date > cutoff_dt:
                        filtered_entries.append(entry)
                else:
                    skipped_entries += 1
    
    print(f"Loaded {total_entries} total entries")
    print(f"Skipped {skipped_entries} entries with missing date_reported")
    print(f"Found {len(filtered_entries)} entries after {cutoff_date}")
    
    # Write filtered entries to output JSONL file
    print(f"Writing filtered entries to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in filtered_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"Successfully saved {len(filtered_entries)} entries to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter entries from bbb_2020_2025.jsonl where date_reported is after May 14, 2025")
    parser.add_argument(
        "--input",
        type=str,
        default="bbb_2020_2025.jsonl",
        help="Input JSONL file path (default: bbb_2020_2025.jsonl)"
    )
    parser.add_argument(
        "--cutoff_date",
        type=str,
        default="May 14, 2025",
        help="Cutoff date in format 'Month Day, Year' (default: May 14, 2025)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL file path (default: bbb_unseen.jsonl)"
    )
    
    args = parser.parse_args()
    
    # Get the directory of this script to resolve relative paths
    script_dir = Path(__file__).parent
    input_file = script_dir / args.input
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    # Generate output filename if not provided
    if args.output is None:
        output_file = script_dir / "bbb_unseen.jsonl"
    else:
        output_file = Path(args.output)
    
    filter_bbb_unseen(str(input_file), str(output_file), args.cutoff_date)

