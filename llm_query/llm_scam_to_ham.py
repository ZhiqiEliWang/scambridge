import json
import csv
import ast
from tqdm import tqdm
import re
from pathlib import Path
import random
import hydra
from omegaconf import DictConfig

from interfaces import LLM_Interface
from utils import RateLimiter, write_jsonl, load_done_ids, mkdir_p


def load_jsonl(file_path):
    ret_list = []
    with open(file_path, "r") as f:
        for line in f:
            ret_list.append(json.loads(line))
    return ret_list

def one_step_scam_to_ham(scam_message):
    prompt = f"""
    You are tasked with creating a legitimate, harmless version of a scam message while preserving its format and communication style.

ORIGINAL SCAM MESSAGE:

{scam_message}

INSTRUCTIONS:
1. Identify the platform (email/SMS/phone/social media) and maintain its format
2. Identify the general topic/scenario (e.g., banking, delivery, prize, job offer)
3. Generate a COMPLETELY LEGITIMATE version that:
   - Keeps the same platform format and structure
   - Maintains similar length and style
   - Addresses a similar topic but in a legitimate context

OUTPUT FORMAT:
Your response should be a JSON entry in the format of {{\"message\": \"<the message>\"}}

Generate the harmless version below:
    """

    return prompt


# def identify_features(scam_message):
#     """
#     Only asking LLM to identify features in the scam message.
#     """


# def generate_based_on_features(features):
#     """
#     based on the features extracted from the "identify_features" prompt, generate a ham message
#     """

#     prompt = f"""
# Generate a LEGITIMATE email based on these features.
# {features}
# This email should look like you sampled from a distribution of legitimate emails that people receive
#     """

#     return prompt


def generate_with_llm(message, llm_interface, verbose=False):
    query = one_step_scam_to_ham(message)
    if verbose:
        print(f"Current query:\n{query}\n")

    response = llm_interface.llm_synthesize_data(query)
    if verbose:
        print(f"Response from:\n{response}\n")
    return response


@hydra.main(config_path="../config/llm_query", config_name="config")
def main(cfg: DictConfig):
    # seed
    random.seed(cfg.seed)

    # directory
    scams = load_jsonl(cfg.input_file)
    if cfg.test:
        scams = scams[:3]

    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)
    mkdir_p(cfg.output_directory)

    if cfg.test:
        if cfg.verbose:
            print("Running in test mode. Generating a small number of samples.")


    rate_limiter = RateLimiter(cfg.rpm)
    llm_interface = LLM_Interface(cfg.llm, generation_schema="diverse")

    # copy the scam messages to the new file
    for scam in scams:
        if scam["id"] in done:
            continue
        write_jsonl(out_path, {"id": scam["id"], "message": scam["message"], "pt": scam["pt"], "scam": 1})

    # generate synthetic dataset using the loaded or generated scenarios
    id = len(scams)
    for scam in tqdm(scams, desc="Generating scam samples"):
        if id in done:
            id += 1
            continue
        for i in range(5):
            rate_limiter.wait_if_needed()
            response = generate_with_llm(scam["message"], llm_interface, verbose=cfg.verbose)

            last_raw_response = response
            response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
            try:
                json_response = json.loads(response)
                break
            except json.JSONDecodeError:
                print(f"Attempt {i+1}/5: Failed to parse JSON from response: {response}")
                if i == 4: # If it's the last attempt
                    print("Failed to parse JSON after 5 attempts. Storing empty annotation.")
                    json_response = {
                        "error": "Failed to parse JSON after 5 attempts",
                        "last_raw_response": last_raw_response
                    }
        write_jsonl(out_path, {"id": id, "message": json_response["message"], "pt": {}, "scam": 0})
        id += 1
    # write the meta data of this run
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "input_file": str(cfg.input_file),
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data}) 


if __name__ == "__main__":
    main()