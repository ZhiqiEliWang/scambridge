#!/usr/bin/env python3
"""
Script to replace '"response"' with '"messages"' in a JSONL file.
"""

import sys
from pathlib import Path
import hydra
from omegaconf import DictConfig


def replace_response_with_messages(input_file, output_file=None):
    """
    Replace all occurrences of '"response"' with '"messages"' in a JSONL file.
    
    Args:
        input_file (str): Path to the input JSONL file
        output_file (str, optional): Path to the output file. If None, overwrites input file.
    """
    input_path = Path(input_file)
    
    if not input_path.exists():
        print(f"Error: File '{input_file}' does not exist.")
        return False
    
    # If no output file specified, use the input file (overwrite)
    output_path = Path(output_file) if output_file else input_path
    
    try:
        # Read the file content
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Count occurrences before replacement
        count_before = content.count('"response"')
        
        # Replace all occurrences of "response" with "messages"
        modified_content = content.replace('"response"', '"messages"')
        
        # Count occurrences after replacement (should be 0)
        count_after = modified_content.count('"response"')
        replacements_made = count_before - count_after
        
        # Write the modified content
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(modified_content)
        
        print(f"Successfully processed '{input_file}'")
        print(f"Replaced {replacements_made} occurrences of '"response"' with '"messages"'")
        
        if output_file:
            print(f"Output saved to: '{output_file}'")
        else:
            print("Original file has been updated.")
        
        return True
        
    except Exception as e:
        print(f"Error processing file: {e}")
        return False


@hydra.main(config_path="../config/exp_utility_scripts", config_name="config")
def main(cfg: DictConfig):
    success = replace_response_with_messages(cfg.input_file, cfg.output)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
