import json
import sys

def process_jsonl(input_file, output_file=None):
    """
    Process a JSONL file and add 'scam' field based on 'id' value.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file (if None, overwrites input file)
    """
    # If no output file specified, create a temp name
    if output_file is None:
        output_file = input_file + '.tmp'
        overwrite = True
    else:
        overwrite = False
    
    processed_lines = []
    
    # Read and process the file
    try:
        with open(input_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # Skip empty lines
                    continue
                
                try:
                    data = json.loads(line)
                    
                    # Check if 'id' key exists
                    if 'id' in data:
                        id_value = data['id']
                        
                        # Add 'scam' field based on id value
                        if 0 <= id_value < 1000:
                            data['scam'] = 1
                        elif 1000 <= id_value < 2000:
                            data['scam'] = 0
                        # If id is outside these ranges, don't add 'scam' field
                    
                    processed_lines.append(json.dumps(data))
                    
                except json.JSONDecodeError as e:
                    print(f"Warning: Line {line_num} is not valid JSON: {e}")
                    # Keep the original line if it's not valid JSON
                    processed_lines.append(line)
        
        # Write the processed data
        with open(output_file, 'w') as f:
            for line in processed_lines:
                f.write(line + '\n')
        
        # If overwriting, replace the original file
        if overwrite:
            import os
            os.replace(output_file, input_file)
            print(f"Successfully processed {input_file}")
        else:
            print(f"Successfully processed {input_file} -> {output_file}")
            
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error processing file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python script.py <input_file.jsonl> [output_file.jsonl]")
        print("If output_file is not specified, the input file will be modified in place.")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    process_jsonl(input_file, output_file)