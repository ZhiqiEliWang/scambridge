import argparse
import json
import csv
import ast
from tqdm import tqdm
from interfaces import query_llm
import re

def load_markers(file_path):
    with open(file_path, 'r') as f:
        d = json.load(f)
    return d.get("markers", None)

def load_messages(file_path):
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


def apply_template(markers, messages):
    template = """You are an expert in identifying romance scams. Your task is to analyze the user messages provided below. 
                For each marker listed, you must determine if it is present in the messages.

                Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON.

                The JSON object should be a dictionary where each key is a marker's name. The value for each key should be an object with three fields:
                - "classification": 1 if the marker is present, 0 if it is absent.
                - "reasoning": A brief, one-sentence explanation for your classification.
                - "quote": The single, most representative quote from the messages that justifies your reasoning. If no specific quote applies, use an empty string "".
                """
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
    args = parser.parse_args()

    markers = load_markers(args.markers_file)
    messages = load_messages(args.raw_data_directory)
    if args.test:
        messages = messages[:2]

    output_file_path = f"{args.output_directory}/{args.output_file}"
    all_responses = []
    
    for message in tqdm(messages, desc="querying messages"):
        query = apply_template(markers, message)
        response = query_llm(query, args.llm, markers)
        print(response)

        # parse the response as json 
        response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
        try:
            json_response = json.loads(response)
        except json.JSONDecodeError:
            print(f"Failed to parse JSON from response: {response}")
            json_response = {}
        
        # Combine message and response
        entry = {
            "message": message,
            "annotation": json_response
        }
        all_responses.append(entry)

    # Write all responses to file
    with open(output_file_path, 'w') as f:
        json.dump(all_responses, f, indent=2)


if __name__ == "__main__":
    main()