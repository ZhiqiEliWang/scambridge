"""
Unified backbone for LLM querying tasks.
Handles marking and scam-to-ham conversion tasks.
"""
from typing import Any


import json
from tqdm import tqdm
from pathlib import Path
import hydra
from omegaconf import DictConfig
import pandas as pd
import pickle
import pydantic
import time

from llm_query.interfaces import LLM_Interface
from llm_query.utils import RateLimiter, msg_id, write_jsonl, load_done_ids, load_markers, mkdir_p, load_csv
from llm_query.templates import (apply_marking_template, apply_scam_to_ham_template, apply_scam_classification_template, 
                        apply_scam_classification_template_reduced_fp, apply_scam_cleaning_template,
                        apply_scam_classification_template_analytical,
                        apply_reasoning_correction_template, ScamClassificationResponse, Features)
from llm_query.response_handlers import (handle_marking_response, handle_scam_to_ham_response, 
                    handle_scam_classification_response, handle_scam_cleaning_response, handle_reasoning_correction_response)

from data.dataset import load_hf_dataset


def load_jsonl_as_dicts(file_path):
    """
    Load JSONL file into list of dicts.
    """
    ret_list = []
    with open(file_path, "r") as f:
        for line in f:
            ret_list.append(json.loads(line))
    return ret_list


def run_marking_task(cfg, llm_interface, rate_limiter):
    """Run the marking task."""
    markers = load_markers(cfg.markers_file)
    
    # Handle 2 types of dataset (csv as external dataset (no id), and jsonl as our dataset)
    if "csv" in cfg.raw_data_directory:
        messages = load_csv(cfg.raw_data_directory)
        ids = [msg_id(m) for m in messages]
        id_msg_gt_zip = zip(ids, messages, [None]*len(messages))
    elif "jsonl" in cfg.raw_data_directory:
        from utils import load_jsonl as utils_load_jsonl
        id_msg_gt_zip = utils_load_jsonl(cfg.raw_data_directory)
    else:
        raise ValueError("Unsupported raw data directory format (not csv nor jsonl)")

    if cfg.test:
        id_msg_gt_zip = list(id_msg_gt_zip)[:2]

    out_path = Path(cfg.output_directory) / cfg.output_file
    mkdir_p(cfg.output_directory)
    done = load_done_ids(out_path)

    if cfg.verbose:
        print("first 2 messages:\n", list(id_msg_gt_zip)[:2])

    for id, message, gt in tqdm(id_msg_gt_zip, desc="querying messages", total=len(list(id_msg_gt_zip))):
        if id in done:
            continue
        
        query = apply_marking_template(markers, message, cfg.binary)
        if cfg.verbose:
            print(f"Query for message ID {id}:\n{query}\n")

        # Make LLM query with retries
        json_response = {}
        for i in range(5):
            rate_limiter.wait_if_needed()
            response = llm_interface.llm_marking(query, markers)
            if cfg.verbose:
                print(response.content)
            
            json_response = handle_marking_response(response.content, markers)
            if "error" not in json_response:
                break
        
        # Write output
        output_record = {"id": id, "message": message, "annotation": json_response}
        if cfg.gt and gt is not None:
            output_record["scam"] = gt
        write_jsonl(out_path, output_record)

    # Write metadata
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "task": "marking",
        "markers_file": cfg.markers_file,
        "llm": cfg.llm,
        "raw_data_directory": cfg.raw_data_directory,
        "output_directory": cfg.output_directory,
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "total_messages": len(list(id_msg_gt_zip)),
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})


def run_scam_to_ham_task(cfg, llm_interface, rate_limiter):
    """Run the scam-to-ham conversion task."""
    import random
    random.seed(cfg.seed)
    
    scams = load_jsonl_as_dicts(cfg.input_file)
    if cfg.test:
        scams = scams[:3]

    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)
    mkdir_p(cfg.output_directory)

    if cfg.verbose:
        print("Running in test mode. Generating a small number of samples.")

    # Copy the scam messages to the new file
    for scam in scams:
        if scam["id"] in done:
            continue
        write_jsonl(out_path, {"id": scam["id"], "message": scam["message"], "pt": scam.get("pt", {}), "scam": 1})

    # Generate synthetic dataset
    id = len(scams)+1 # start from the next id
    for scam in tqdm(scams, desc="Generating scam samples"):
        if id in done:
            id += 1
            continue
        
        # Query LLM with retries
        json_response = {}
        for _ in range(5):
            rate_limiter.wait_if_needed()
            query = apply_scam_to_ham_template(scam["message"])
            if cfg.verbose:
                print(f"Current query:\n{query}\n")
            
            response = llm_interface.llm_synthesize_data(query)
            if cfg.verbose:
                print(f"Response from:\n{response.content}\n")
            
            json_response = handle_scam_to_ham_response(response.content)
            if "error" not in json_response:
                break
        
        write_jsonl(out_path, {"id": id, "message": json_response.get("message", ""), "pt": {}, "scam": 0})
        id += 1
    
    # Write metadata
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "task": "scam_to_ham",
        "input_file": str(cfg.input_file),
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})


def run_scam_classification_task(cfg, llm_interface, rate_limiter, template):
    """
    Run the scam classification task.
    result headers: id, message, gt, prediction_wo_pt, prediction_with_pt, pt_identified (a dict)
    """
    dataset = load_hf_dataset([cfg.dataset], train_ratio=1, seed=cfg.seed)

    if cfg.test:
        dataset = dataset[:3]

    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)
    mkdir_p(cfg.output_directory)
    
    i = 1 # start from 1 since psyscam is 1-indexed
    if template == "apply_scam_classification_template_reduced_fp":
        template_func = apply_scam_classification_template_reduced_fp
    elif template == "apply_scam_classification_template":
        template_func = apply_scam_classification_template
    elif template == "apply_scam_classification_template_analytical":
        template_func = apply_scam_classification_template_analytical
    else:
        raise ValueError(f"Unknown template: {template}.")

    for row in tqdm(dataset, desc="Classifying scams"):
        message = row["text"]
        label = row["labels"]
        if i in done:
            i += 1
            continue
        
        results = {}
        results["id"] = i
        results["message"] = message
        results["gt"] = int(label)
        
        rate_limiter.wait_if_needed()
        for _ in range(5):
            system_prompt, user_prompt, response_schema = template_func(message, pt_step=False)
            response = llm_interface.llm_scam_classification(user_prompt, system_prompt, response_schema, cfg.cache_system_prompt, 
                                                             reasoning_effort=cfg.get("gpt_reasoning_effort"))
            json_response = handle_scam_classification_response(response_schema, response.content)
            if "error" not in json_response:
                break
        results["prediction_wo_pt"] = json_response["scam"]
        results["thinking_wo_pt"] = response.thinking
        results["raw_output_wo_pt"] = response.content
        
        rate_limiter.wait_if_needed()
        for _ in range(5):
            system_prompt, user_prompt, response_schema = template_func(message, pt_step=True)
            response = llm_interface.llm_scam_classification(user_prompt, system_prompt, response_schema, cfg.cache_system_prompt,
                                                             reasoning_effort=cfg.get("gpt_reasoning_effort"))
            json_response = handle_scam_classification_response(response_schema, response.content)
            if "error" not in json_response:
                break
        results["prediction_with_pt"] = json_response["scam"]
        results["pt_identified"] = json_response["features"]
        results["thinking_with_pt"] = response.thinking
        results["raw_output_with_pt"] = response.content
        write_jsonl(out_path, results)
        i += 1

    # Write metadata
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "task": "scam_classification",
        "dataset": cfg.dataset,
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "cache_system_prompt": cfg.cache_system_prompt,
        "template": template,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})
    print(f"Output file: {out_path}")


def run_reasoning_correction_task(cfg, llm_interface: LLM_Interface, rate_limiter: RateLimiter):
    """
    Run the reasoning correction task.
    """
    def dict_list_to_dict(dict_list):
        return {entry["id"]: entry for entry in dict_list if "id" in entry}
    # load entries that needs correction
    input_dict_list = dict_list_to_dict(load_jsonl_as_dicts(cfg.reasoning_to_be_corrected))
    ground_truth_dict_list = dict_list_to_dict(load_jsonl_as_dicts(cfg.ground_truth_data))
    
    # Load already processed IDs
    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)
    mkdir_p(cfg.output_directory)
    
    for id in tqdm(input_dict_list.keys(), total=len(input_dict_list), desc="Reasoning Correction"):
        id = int(id)
        if id in done:
            continue
        
        input_entry = input_dict_list[id]
        ground_truth_entry = ground_truth_dict_list[id] 
        pts_input = sorted([pt for pt in input_entry["pt_identified"].keys() if input_entry["pt_identified"][pt] != ""])
        pts_gt = sorted([pt for pt in ground_truth_entry["features"].keys() if ground_truth_entry["features"][pt] == 1])
        if input_entry["prediction_with_pt"] != input_entry["gt"] or pts_input != pts_gt:
            json_response = {"error": "Max retries exceeded"}
            for attempt in range(5):
                try:
                    system_prompt, user_prompt, response_schema = apply_reasoning_correction_template(input_entry["message"], input_entry["thinking_with_pt"], ground_truth_entry["scam"], str(ground_truth_entry["features"]))
                    response = llm_interface.llm_reasoning_correction(user_prompt, system_prompt, response_schema, cfg.cache_system_prompt,
                                                               reasoning_effort=cfg.get("gpt_reasoning_effort"))
                    json_response = handle_reasoning_correction_response(response_schema, response.content)
                    if "error" not in json_response:
                        break
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed for ID {id}: {type(e).__name__}: {str(e)}")
                    json_response = {"error": f"{type(e).__name__}: {str(e)}"}
                    if attempt < 4:  # Don't sleep on last attempt
                        time.sleep(2)  # Brief delay before retry
                    else:
                        # Re-raise the exception on the last attempt to crash the script
                        raise
            if "error" in json_response:
                raise RuntimeError(f"Failed to process ID {id} after 5 attempts: {json_response.get('error')}")
            reconstrcted_raw_output_with_pt = ScamClassificationResponse(scam=input_entry["gt"], features=Features.from_dict(json_response["corrected_pt_output"])).model_dump_json()
            entry_to_write = {"id": input_entry["id"], 
            "message": input_entry["message"], 
            "gt": input_entry["gt"], 
            "prediction_with_pt": input_entry["prediction_with_pt"], 
            "correct_reasoning": json_response["corrected_reasoning"], 
            "corrected_pt_output": json_response["corrected_pt_output"],
            "corrected_raw_output_with_pt": reconstrcted_raw_output_with_pt,
            "editor_model_thinking": response.thinking,
            "llm_corrected": True
            }
        else:
            entry_to_write = {
                "id": input_entry["id"], 
                "message": input_entry["message"], 
                "gt": input_entry["gt"], 
                "prediction_with_pt": input_entry["prediction_with_pt"], 
                "correct_reasoning": input_entry["thinking_with_pt"],
                "corrected_pt_output": input_entry["pt_identified"],
                "corrected_raw_output_with_pt": input_entry["raw_output_with_pt"],
                "editor_model_thinking": input_entry["thinking_with_pt"],
                "llm_corrected": False
            }
        write_jsonl(out_path, entry_to_write)

    # Write metadata
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "task": "reasoning_correction",
        "input_file": str(cfg.reasoning_to_be_corrected),
        "ground_truth_file": str(cfg.ground_truth_data),
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "cache_system_prompt": cfg.cache_system_prompt,
        "template": cfg.template,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})
    print(f"Output file: {out_path}")

def run_scam_cleaning_task_bbb(cfg, llm_interface: LLM_Interface, rate_limiter: RateLimiter):
    """
    Run the scam cleaning task. Only for BBB dataset.
    """
    dataset = load_jsonl_as_dicts(cfg.input_file)
    if cfg.test:
        dataset = dataset[:3]
    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)
    mkdir_p(cfg.output_directory)

    for row in tqdm(dataset, desc="Cleaning scams"):
        if row["scam_id"] in done:
            continue
        results = {}
        results["id"] = row["scam_id"]
        results["original_description"] = row["description"]
        rate_limiter.wait_if_needed()
        for _ in range(5):
            system_prompt, user_prompt, response_schema = apply_scam_cleaning_template(row["description"])
            response = llm_interface.llm_scam_cleaning(user_prompt, system_prompt, response_schema, cfg.cache_system_prompt,
                                                       reasoning_effort=cfg.get("gpt_reasoning_effort"))
            json_response = handle_scam_cleaning_response(response_schema, response.content)
            if "error" not in json_response:
                break
            else:
                print(f"Error: {json_response}")
        if "error" in json_response:
            continue
        results["message"] = json_response["message"]
        results["type"] = json_response["type"]
        results["confidence"] = json_response["confidence"]
        results["reason"] = json_response["reason"]
        results["notes"] = json_response["notes"]
        results["thinking"] = response.thinking

        write_jsonl(out_path, results)

    # Write metadata
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "task": "scam_cleaning",
        "input_file": str(cfg.input_file),
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "cache_system_prompt": cfg.cache_system_prompt,
        "template": cfg.template,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data})
    print(f"Output file: {out_path}")
    


@hydra.main(config_path="../config/llm_query", config_name="base", version_base=None)
def main(cfg: DictConfig):
    """
    Main entry point that routes to appropriate task handler based on config.
    """
    # Initialize common components
    rate_limiter = RateLimiter(getattr(cfg, "rpm", 0)) # most of the time, rpm is not set, so we use 0 as default
    llm_interface = LLM_Interface(cfg.llm, generation_schema=cfg.generation_schema)

    # Route to appropriate task handler
    task = cfg.get("task", None)
    if task == "marking":
        run_marking_task(cfg, llm_interface, rate_limiter)
    elif task == "scam_to_ham":
        run_scam_to_ham_task(cfg, llm_interface, rate_limiter)
    elif task == "scam_classification":
        run_scam_classification_task(cfg, llm_interface, rate_limiter, template=cfg.template)
    elif task == "scam_cleaning":
        run_scam_cleaning_task_bbb(cfg, llm_interface, rate_limiter)
    elif task == "reasoning_correction":
        run_reasoning_correction_task(cfg, llm_interface, rate_limiter)
    else:
        raise ValueError(f"Unknown task: {task}. Must be one of: marking, scam_to_ham, scam_classification, scam_cleaning, reasoning_correction")


if __name__ == "__main__":
    main()

