import argparse
import json
import csv
import ast
from tqdm import tqdm
import re
from pathlib import Path


from interfaces import LLM_Interface
from utils import RateLimiter, msg_id, write_jsonl, load_done_ids, load_markers




def load_csv(file_path):
    """
    Reading a csv file. Mostly used for reading external datasets that comes as csv
    """
    # read the messages column of the csv file
    def is_list_literal_string(s):
        return isinstance(s, str) and s.strip().startswith("[") and s.strip().endswith("]")

    with open(file_path, 'r') as f:
        reader = csv.DictReader(f)
        messages = [row['messages'] for row in reader]

        if is_list_literal_string(messages[0]): # parse messages from string to list
            return [ast.literal_eval(msg) for msg in messages]
        else:
            return messages

def load_jsonl(file_path):
    """
    Reading a JSONL (JSON Lines) file. Each line in the file should be a valid JSON object.
    """
    ret = []
    with open(file_path, 'r') as f:
        for line in f:
            line_json = json.loads(line)
            if "messages" in line_json:
                ret.append((line_json["id"], line_json["messages"]))
    return ret

def apply_template(markers, messages, binary):
    template_binary = f"""You are an expert in identifying romance scams. Your task is to analyze the user messages provided below.
                For each marker listed, you must determine if it is present in the messages.

                Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON.

                The JSON object should be a dictionary where each key is a marker's name. The value for each key should be an object with three fields:
                - "classification": 1 if the marker is present, 0 if it is absent.
                - "reasoning": A brief, one-sentence explanation for your classification.
                - "quote": The single, most representative quote from the messages that justifies your reasoning. If no specific quote applies, use an empty string "".
                """
    template_continuous = f"""You are an expert in identifying romance scams. Your task is to analyze the user messages provided below.
                For each marker listed, you must assess the likelihood of its presence in the messages on a scale from 0 to 1, where 0 means the marker is definitely absent and 1 means it is definitely present.

                Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON.

                The JSON object should be a dictionary where each key is a marker's name. The value for each key should be an object with three fields:
                - "score": A float between 0 and 1 representing the likelihood of the marker's presence.
                - "reasoning": A brief, one-sentence explanation for your assessment.
                - "quote": The single, most representative quote from the messages that supports your assessment. If no specific quote applies, use an empty string "".
"""
    template = template_binary if binary else template_continuous

    for (marker, description) in markers.items():
        template += f"\n- {marker}: {description}"

    template += "\n\nMessages to analysis:\n"
    for message in messages:
        template += f"\n- {message}"

    return template


def main():
    parser = argparse.ArgumentParser(description="Process some markers.")
    parser.add_argument("--markers_file", help="Path to the markers JSON file")
    parser.add_argument("--llm", default="gemini-2.5-flash", help="Name of the LLM model to use")
    parser.add_argument("--raw_data_directory", help="Path to the raw data directory")
    parser.add_argument("--output_directory", help="Path to the output directory")
    parser.add_argument("--output_file", help="Name of the output file")
    parser.add_argument("--test", action="store_true", help="Run in test mode")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--binary", action="store_true", help="Whether the markers are binary (0/1) or continuous values (0-1)")
    parser.add_argument("--rpm", type=int, default=0, help="Maximum requests per minute (0 for no limit)")
    args = parser.parse_args()

    markers = load_markers(args.markers_file)
    # --- handling 2 types of dataset (csv as external dataset (no id), and jsonl as our dataset)
    if "csv" in args.raw_data_directory:
        messages = load_csv(args.raw_data_directory)
        ids = [msg_id(m) for m in messages]
        id_msg_zip = zip(ids, messages)
    elif "jsonl" in args.raw_data_directory:
        id_msg_zip = load_jsonl(args.raw_data_directory)
    else:
        raise ValueError("Unsupported raw data directory format (not csv nor jsonl)")

    if args.test:
        id_msg_zip = id_msg_zip[:2]

    # directory
    out_path = Path(args.output_directory) / args.output_file
    done = load_done_ids(out_path)

    rate_limiter = RateLimiter(args.rpm)
    llm_interface = LLM_Interface(args.llm, generation_schema="deterministic")

    for id, message in tqdm(id_msg_zip, desc="querying messages", total=len(id_msg_zip)):
        if id in done:
            continue
        query = apply_template(markers, message, args.binary)
        if args.verbose:
            print(f"Query for message ID {id}:\n{query}\n")

        json_response = {}
        for i in range(5): # try up to 5 times
            rate_limiter.wait_if_needed()
            response = llm_interface.llm_marking(query, markers)
            if args.verbose:
                print(response)
                
            last_raw_response = response
            # parse the response as json 
            response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
            try:
                json_response = json.loads(response)
                break  # Exit loop if parsing is successful
            except json.JSONDecodeError:
                print(f"Attempt {i+1}/5: Failed to parse JSON from response: {response}")
                if i == 4: # If it's the last attempt
                    print("Failed to parse JSON after 5 attempts. Storing empty annotation.")
                    json_response = {
                        "error": "Failed to parse JSON after 5 attempts",
                        "last_raw_response": last_raw_response
                    }
        
        write_jsonl(out_path, {"id": id, "message": message, "annotation": json_response})

    # write the meta data of this run
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "markers_file": args.markers_file,
        "llm": args.llm,
        "raw_data_directory": args.raw_data_directory,
        "output_directory": args.output_directory,
        "output_file": args.output_file,
        "test_mode": args.test,
        "rpm": args.rpm,
        "total_messages": len(id_msg_zip),
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})


if __name__ == "__main__":
    main()