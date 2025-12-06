#!/usr/bin/env python3
"""
Aggregate all JSON files from bbb_data subdirectories into a single dataset file.
Outputs in JSONL format (one JSON object per line) for efficient processing of large datasets.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any


def find_json_files(data_dir: Path) -> List[Path]:
    """Find all JSON files in subdirectories, excluding _resume.json."""
    json_files = []
    for year_dir in data_dir.iterdir():
        if year_dir.is_dir():
            for json_file in year_dir.glob("*.json"):
                json_files.append(json_file)
    return sorted(json_files)


def load_json_file(file_path: Path) -> List[Dict[Any, Any]]:
    """Load a JSON file and return its contents as a list."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def aggregate_bbb_data(data_dir: str, output_file: str):
    """
    Aggregate all JSON files from bbb_data into a single JSONL dataset file.
    Uses JSONL format (one JSON object per line) for memory-efficient processing.
    
    Args:
        data_dir: Path to the bbb_data directory
        output_file: Path to the output aggregated JSONL file
    """
    data_dir_path = Path(data_dir)
    json_files = find_json_files(data_dir_path)
    
    if not json_files:
        print(f"No JSON files found in {data_dir}")
        return
    
    print(f"Found {len(json_files)} JSON files to aggregate:")
    for json_file in json_files:
        print(f"  - {json_file}")
    
    total_entries = 0
    
    print(f"\nWriting aggregated dataset to {output_file} (JSONL format)...")
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for json_file in json_files:
            print(f"Loading {json_file.name}...")
            entries = load_json_file(json_file)
            
            # Write each entry as a separate line (JSONL format)
            for entry in entries:
                json.dump(entry, out_f, ensure_ascii=False)
                out_f.write('\n')
            
            total_entries += len(entries)
            print(f"  Added {len(entries)} entries (total: {total_entries})")
    
    print(f"Done! Aggregated {total_entries} entries from {len(json_files)} files into {output_file}")


if __name__ == "__main__":
    import sys
    
    # Default paths
    default_data_dir = "data/bbb_data"
    default_output_file = "data/bbb_data/bbb_2020-2025.jsonl"
    
    # Allow command-line arguments
    data_dir = sys.argv[1] if len(sys.argv) > 1 else default_data_dir
    output_file = sys.argv[2] if len(sys.argv) > 2 else default_output_file
    
    aggregate_bbb_data(data_dir, output_file)

