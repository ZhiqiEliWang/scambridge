import csv
import json
import argparse
import ast
from pathlib import Path
from collections import defaultdict

def extract_pt_pairs_simple(csv_file_path, json_file_path, output_format='pairs'):
    """
    Extract PT label-example pairs from CSV into a clean JSON format.
    
    Args:
        csv_file_path: Path to input CSV file
        json_file_path: Path to output JSON file
        output_format: 'pairs' for list of pairs, 'dict' for label->examples dict, 
                      'training' for fine-tuning format
    """
    
    pt_pairs = []
    pt_dict = defaultdict(list)
    
    print(f"Reading CSV file: {csv_file_path}")
    
    with open(csv_file_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row_num, row in enumerate(reader, 1):
            # Parse only the PTs column
            pts_value = row.get('PTs', '').strip()
            if pts_value:
                try:
                    # Safely evaluate the string as a Python literal (dictionary)
                    pts_data = ast.literal_eval(pts_value)
                    
                    if isinstance(pts_data, dict):
                        # Extract PT label-example pairs
                        for pt_label, example in pts_data.items():
                            # Clean format for pairs list
                            pt_pairs.append({
                                "pt": pt_label,
                                "example": example
                            })
                            # Also store in dict format
                            pt_dict[pt_label].append(example)
                    else:
                        print(f"Warning: Row {row_num} 'PTs' column is not a dictionary")
                
                except (ValueError, SyntaxError) as e:
                    print(f"Warning: Could not parse row {row_num}: {e}")
    
    # Print summary
    print(f"\n=== Extraction Summary ===")
    print(f"Total PT pairs extracted: {len(pt_pairs)}")
    print(f"Unique PT labels: {len(pt_dict)}")
    
    if pt_dict:
        print(f"\n=== PT Label Distribution ===")
        for label in sorted(pt_dict.keys()):
            print(f"  {label}: {len(pt_dict[label])} examples")
    
    # Prepare output based on format
    if output_format == 'pairs':
        # Simple list of pt-example pairs
        output_data = pt_pairs
        
    elif output_format == 'dict':
        # Dictionary mapping PT labels to lists of examples
        output_data = dict(pt_dict)
        
    elif output_format == 'training':
        # Format suitable for fine-tuning (prompt-completion pairs)
        output_data = []
        for pair in pt_pairs:
            output_data.append({
                "prompt": f"Identify the persuasion technique in this example: {pair['example']}",
                "completion": pair['pt']
            })
    
    elif output_format == 'minimal':
        # Ultra-minimal format: just PT: example
        output_data = {pair['pt']: pair['example'] for pair in pt_pairs}
        
    else:  # labeled format
        # Each example labeled with its PT
        output_data = []
        for pair in pt_pairs:
            output_data.append({
                "text": pair['example'],
                "label": pair['pt']
            })
    
    # Write to JSON file
    with open(json_file_path, 'w', encoding='utf-8') as jsonfile:
        json.dump(output_data, jsonfile, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Clean dataset saved to: {json_file_path}")
    print(f"✓ Format: {output_format}")
    return True

def extract_to_jsonl(csv_file_path, jsonl_file_path, format_type='simple'):
    """
    Extract PT pairs to JSONL format (one pair per line).
    """
    print(f"Reading CSV file: {csv_file_path}")
    
    pairs_written = 0
    
    with open(csv_file_path, 'r', encoding='utf-8') as csvfile, \
         open(jsonl_file_path, 'w', encoding='utf-8') as jsonlfile:
        
        reader = csv.DictReader(csvfile)
        
        for row_num, row in enumerate(reader, 1):
            pts_value = row.get('PTs', '').strip()
            if pts_value:
                try:
                    pts_data = ast.literal_eval(pts_value)
                    
                    if isinstance(pts_data, dict):
                        for pt_label, example in pts_data.items():
                            if format_type == 'simple':
                                pair = {"pt": pt_label, "example": example}
                            elif format_type == 'training':
                                pair = {
                                    "prompt": f"Identify the persuasion technique: {example}",
                                    "completion": pt_label
                                }
                            else:  # labeled
                                pair = {"text": example, "label": pt_label}
                            
                            jsonlfile.write(json.dumps(pair, ensure_ascii=False) + '\n')
                            pairs_written += 1
                
                except (ValueError, SyntaxError) as e:
                    print(f"Warning: Could not parse row {row_num}: {e}")
    
    print(f"\n✓ Extracted {pairs_written} PT pairs")
    print(f"✓ Clean JSONL saved to: {jsonl_file_path}")
    return True

def main():
    parser = argparse.ArgumentParser(
        description='Extract clean PT label-example pairs for fine-tuning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Output formats:

  pairs:     List of {"pt": "...", "example": "..."} objects
  dict:      Dictionary mapping PT labels to lists of examples
  training:  {"prompt": "...", "completion": "..."} for fine-tuning
  labeled:   {"text": "...", "label": "..."} for classification
  minimal:   Simple {"PT_label": "example"} mapping

Example usage:
  python %(prog)s input.csv output_dir/                    # Default pairs format
  python %(prog)s input.csv . --format dict               # PT->examples dictionary
  python %(prog)s input.csv . --format training           # Fine-tuning format
  python %(prog)s input.csv . --jsonl                     # JSONL output
  python %(prog)s input.csv . --jsonl --format training   # Training JSONL
        '''
    )
    
    parser.add_argument(
        'input_csv',
        help='Path to the input CSV file'
    )
    
    parser.add_argument(
        'output_dir',
        help='Directory where the output file will be saved'
    )
    
    parser.add_argument(
        '-o', '--output-name',
        help='Custom name for the output file (without extension)',
        default=None
    )
    
    parser.add_argument(
        '-f', '--format',
        choices=['pairs', 'dict', 'training', 'labeled', 'minimal'],
        default='pairs',
        help='Output format for the PT pairs (default: pairs)'
    )
    
    parser.add_argument(
        '--jsonl',
        action='store_true',
        help='Output as JSONL (one pair per line) instead of JSON'
    )
    
    args = parser.parse_args()
    
    # Validate input CSV file
    csv_path = Path(args.input_csv)
    if not csv_path.exists():
        print(f"Error: Input CSV file '{args.input_csv}' not found.")
        return 1
    
    if not csv_path.is_file():
        print(f"Error: '{args.input_csv}' is not a file.")
        return 1
    
    # Validate and create output directory if needed
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Created output directory: {output_dir}")
        except Exception as e:
            print(f"Error creating output directory: {e}")
            return 1
    
    if not output_dir.is_dir():
        print(f"Error: '{args.output_dir}' is not a directory.")
        return 1
    
    # Determine output file name and extension
    extension = '.jsonl' if args.jsonl else '.json'
    
    if args.output_name:
        output_filename = args.output_name
        if not output_filename.endswith(extension):
            output_filename += extension
    else:
        output_filename = csv_path.stem + '_pt_pairs' + extension
    
    # Create full output path
    output_path = output_dir / output_filename
    
    # Show configuration
    print(f"=== Configuration ===")
    print(f"Input CSV: {csv_path.absolute()}")
    print(f"Output: {output_path.absolute()}")
    print(f"Format: {args.format}")
    print(f"Type: {'JSONL' if args.jsonl else 'JSON'}")
    print("-" * 50)
    
    # Run the extraction
    if args.jsonl:
        # Use 'simple' format for pairs, keep others as is
        format_type = 'simple' if args.format == 'pairs' else args.format
        success = extract_to_jsonl(str(csv_path), str(output_path), format_type)
    else:
        success = extract_pt_pairs_simple(str(csv_path), str(output_path), args.format)
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())