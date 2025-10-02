from html import parser
import json
from tqdm import tqdm
import re
from pathlib import Path
import hydra
from omegaconf import DictConfig


from interfaces import LLM_Interface
from utils import RateLimiter, msg_id, write_jsonl, load_done_ids, load_markers
from utils import mkdir_p, load_csv, load_jsonl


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


@hydra.main(config_path="../config/llm_query", config_name="config")
def main(cfg: DictConfig):
    markers = load_markers(cfg.markers_file)
    # --- handling 2 types of dataset (csv as external dataset (no id), and jsonl as our dataset)
    if "csv" in cfg.raw_data_directory:
        messages = load_csv(cfg.raw_data_directory)
        ids = [msg_id(m) for m in messages]
        id_msg_gt_zip = zip(ids, messages, [None]*len(messages))
    elif "jsonl" in cfg.raw_data_directory:
        id_msg_gt_zip = load_jsonl(cfg.raw_data_directory)
    else:
        raise ValueError("Unsupported raw data directory format (not csv nor jsonl)")

    if cfg.test:
        id_msg_gt_zip = id_msg_gt_zip[:2]

    # directory
    out_path = Path(cfg.output_directory) / cfg.output_file
    mkdir_p(cfg.output_directory)
    done = load_done_ids(out_path)

    rate_limiter = RateLimiter(cfg.rpm)
    llm_interface = LLM_Interface(cfg.llm, generation_schema="deterministic")

    if cfg.verbose:
        print("first 2 messages:\n", id_msg_gt_zip[:2])

    for id, message, gt in tqdm(id_msg_gt_zip, desc="querying messages", total=len(id_msg_gt_zip)):
        if id in done:
            continue
        query = apply_template(markers, message, cfg.binary)
        if cfg.verbose:
            print(f"Query for message ID {id}:\n{query}\n")

        json_response = {}
        for i in range(5): # try up to 5 times
            rate_limiter.wait_if_needed()
            response = llm_interface.llm_marking(query, markers)
            if cfg.verbose:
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
        if cfg.gt:
            write_jsonl(out_path, {"id": id, "message": message, "scam": gt, "annotation": json_response})
        write_jsonl(out_path, {"id": id, "message": message, "annotation": json_response})

    # write the meta data of this run
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "markers_file": cfg.markers_file,
        "llm": cfg.llm,
        "raw_data_directory": cfg.raw_data_directory,
        "output_directory": cfg.output_directory,
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "total_messages": len(id_msg_gt_zip),
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})


if __name__ == "__main__":
    main()
