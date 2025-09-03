import csv
import json
import argparse
import os
from pathlib import Path

import csv
import json
import ast  # <-- ADD THIS IMPORT AT THE TOP OF YOUR SCRIPT
import os
from pathlib import Path
# ... (keep your other imports and the main function as they are)

def convert_csv_to_jsonl(csv_file_path, jsonl_file_path):
    """
    Convert CSV scam dataset to JSONL format with specific structure.
    
    Args:
        csv_file_path: Path to input CSV file
        jsonl_file_path: Path to output JSONL file
    """
    
    # First pass: Read all unique PTs
    unique_pts = set()
    with open(csv_file_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for i, row in enumerate(reader, 1):
            pts_value = row.get('PTs', '').strip()
            if pts_value:
                try:
                    # MODIFICATION: Safely evaluate the string as a Python literal (dictionary)
                    pts_dict = ast.literal_eval(pts_value)
                    
                    # Ensure the parsed value is a dictionary
                    if isinstance(pts_dict, dict):
                        # The actual PTs are the KEYS of this dictionary
                        unique_pts.update(pts_dict.keys())
                    else:
                        print(f"Warning: Row {i} 'PTs' column did not parse to a dictionary: {pts_value}")

                except (ValueError, SyntaxError):
                    # Handle cases where the string is not a valid dict/literal
                    print(f"Warning: Could not parse 'PTs' value in row {i}: {pts_value}")
                    continue
    
    # Convert to sorted list for consistent ordering
    pt_list = sorted(list(unique_pts))
    
    print(f"Found {len(pt_list)} unique PTs:")
    for i, pt in enumerate(pt_list, 1):
        print(f"  {i}. {pt}")
    
    if len(pt_list) == 0:
        print("\nError: No PTs found in the dataset.")
        print("Please check that the PTs column contains dictionary strings with PT names as keys.")
        return False
    
    # MODIFICATION: Check can be more flexible, but 9 is the target
    if len(pt_list) != 9:
        print(f"\nWarning: Expected 9 PTs but found {len(pt_list)}")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Conversion cancelled.")
            return False
    
    # Second pass: Convert data to JSONL
    with open(csv_file_path, 'r', encoding='utf-8') as csvfile, \
         open(jsonl_file_path, 'w', encoding='utf-8') as jsonlfile:
        
        reader = csv.DictReader(csvfile)
        
        for new_id, row in enumerate(reader, 1):
            # Extract description
            description = row.get('description', '').strip()
            
            # Create PT dictionary with all PTs initialized to 0
            pt_dict = {pt: 0 for pt in pt_list}
            
            # Set the appropriate PTs to 1 based on the PTs column
            pts_value = row.get('PTs', '').strip()
            if pts_value:
                try:
                    # MODIFICATION: Parse the string into a dictionary again
                    current_pts_dict = ast.literal_eval(pts_value)

                    if isinstance(current_pts_dict, dict):
                        # Iterate through the KEYS of the parsed dictionary
                        for pt_key in current_pts_dict.keys():
                            if pt_key in pt_dict:
                                pt_dict[pt_key] = 1
                except (ValueError, SyntaxError):
                    # This row was already flagged in the first pass, so we can just skip it
                    pass

            # Create the JSON object
            json_obj = {
                "id": new_id,
                "message": description,
                "pt": pt_dict,
                "scam": 1
            }
            
            # Write to JSONL file (one JSON object per line)
            jsonlfile.write(json.dumps(json_obj) + '\n')
        
        print(f"\nConversion complete! Processed {new_id} records.")
        print(f"Output saved to: {jsonl_file_path}")
    
    return True

def main():
    # Set up command line argument parser
    parser = argparse.ArgumentParser(
        description='Convert CSV scam dataset to JSONL format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Example usage:
  python %(prog)s input.csv output_dir/
  python %(prog)s data/scams.csv results/
  python %(prog)s scam_dataset.csv . 
        '''
    )
    
    parser.add_argument(
        'input_csv',
        help='Path to the input CSV file'
    )
    
    parser.add_argument(
        'output_dir',
        help='Directory where the output JSONL file will be saved'
    )
    
    parser.add_argument(
        '-o', '--output-name',
        help='Custom name for the output file (default: same as input with .jsonl extension)',
        default=None
    )
    
    # Parse arguments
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
    
    # Determine output file name
    if args.output_name:
        output_filename = args.output_name
        if not output_filename.endswith('.jsonl'):
            output_filename += '.jsonl'
    else:
        # Use input filename with .jsonl extension
        output_filename = csv_path.stem + '.jsonl'
    
    # Create full output path
    output_path = output_dir / output_filename
    
    # Show what will be processed
    print(f"Input CSV: {csv_path.absolute()}")
    print(f"Output JSONL: {output_path.absolute()}")
    print("-" * 50)
    
    # Run the conversion
    success = convert_csv_to_jsonl(str(csv_path), str(output_path))
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main())