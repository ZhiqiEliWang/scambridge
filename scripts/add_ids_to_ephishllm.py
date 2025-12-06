#!/usr/bin/env python3
"""Script to add 'id' key to each entry in ephishLLM.json starting from 1."""

import json
from pathlib import Path


def main():
    file_path = Path(__file__).parent.parent / "data" / "llm_data" / "ephishLLM.json"
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    for idx, entry in enumerate(data, start=1):
        entry["id"] = idx
    
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    print(f"Added 'id' to {len(data)} entries")


if __name__ == "__main__":
    main()

