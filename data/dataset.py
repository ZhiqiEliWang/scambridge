# this script is used to load the datasets from the data/__init__.py file
from data import DATASETS
from typing import Dict, List, Tuple
import csv
import ast
import pandas as pd
import json
from datasets import Dataset

def read_jsonl(file_path: str) -> pd.DataFrame:
    """
    Collapse the jsonl file into a json object
    and read with pandas.read_json
    """
    
    # Read all lines from the JSONL file
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Parse each line as JSON and collect into a list
    data = []
    for line in lines:
        if line.strip():  # Skip empty lines
            data.append(json.loads(line))
    
    # Convert list of dictionaries to DataFrame
    df = pd.DataFrame(data)
    
    return df

def parse_fake_job_posting(title, company_profile=None, description=None, requirements=None, benefits=None):
    message = f"Title: {title}"
    if company_profile is not None:
        message += f"\nCompany Profile: {company_profile}"
    if description is not None:
        message += f"\nDescription: {description}"
    if requirements is not None:
        message += f"\nRequirements: {requirements}"
    if benefits is not None:
        message += f"\nBenefits: {benefits}"
    return message


def strip_message(message :str) -> str:
    """
    Strip the message from the csv file
    """
    # strip the <["> <"]> from the message
    return message.strip("[\"").strip("\"]")


def clean_text_data(text):
    """
    Clean text data to ensure it's a string and handle various data types
    """
    if text is None:
        return ""
    if isinstance(text, list):
        return " ".join([str(item) for item in text if item is not None])
    if isinstance(text, (int, float)):
        if pd.isna(text):
            return ""
        return str(text)
    return str(text)


def load_datasets(ds_name :str, with_ids: bool = False) -> List[Tuple[str, int]] | List[Tuple[str, int, int]]:
    """
    Load the datasets from the data/__init__.py file
    """
    print(f"Loading dataset {ds_name}")
    if ds_name not in DATASETS:
        raise ValueError(f"Dataset {ds_name} not in the dataset list")
    
    path = DATASETS[ds_name]["path"]

    ds = None

    if ds_name == "scamdigger": # https://github.com/Betawolf/scamdiggerprofiles
        df = pd.read_csv(path)
        # remove the <["> <"]> from the message
        df["messages"] = df["messages"].apply(strip_message)
        df["messages"] = df["messages"].apply(clean_text_data)
        ds = [(message, label) for message, label in zip(df["messages"], df["scam"])]
        if with_ids: # dataset has no ids, so we generate id from 1 to len(ds)
            ds = [(message, label, id) for id, (message, label) in enumerate(ds, start=1)]
        else:
            ds = [(message, label) for message, label in ds]

    elif ds_name == "swipestats_english": # https://www.swipestats.io/
        df = read_jsonl(path)
        df["messages"] = df["messages"].apply(clean_text_data)
        ds = [(message, 0) for message in df["messages"]]
        if with_ids: # key is pair_id
            ds = [(message, 0, pair_id) for message, pair_id in zip(df["messages"], df["pair_id"])]
        else:
            ds = [(message, 0) for message in df["messages"]]

    elif ds_name == "romance_scams": # a combination of scamdigger and swipestats_english
        # must have dataset combined (script: data/utils/load_and_save_romance.py)
        df = read_jsonl(path)
        df["message"] = df["message"].apply(clean_text_data)
        ds = [(message, label) for message, label in zip(df["message"], df["label"])]
        if with_ids:
            ds = [(message, label, id) for message, label, id in zip(df["message"], df["label"], df["id"])]
        else:
            ds = [(message, label) for message, label in zip(df["message"], df["label"])]

    elif ds_name == "psyscam" or ds_name == "psyscam_hybrid" or ds_name == "clean_psyscam_hybrid":
        df = read_jsonl(path)
        df["message"] = df["message"].apply(clean_text_data)
        if with_ids:
            ds = [(message, label, id) for message, label, id in zip(df["message"], df["scam"], df["id"])]
        else:
            ds = [(message, label) for message, label in zip(df["message"], df["scam"])]

    elif ds_name == "sms spam collection UCI":
        df = pd.read_csv(path)
        df["data"] = df["data"].apply(strip_message)
        df["data"] = df["data"].apply(clean_text_data)
        ds = [(message, label) for message, label in zip(df["data"], df["label"])]
        if with_ids:
            raise ValueError("with_ids is not supported for sms spam collection UCI dataset")

    elif ds_name == "fake_job_posting":
        df = pd.read_csv(path)
        df["messages"] = df.apply(lambda row: parse_fake_job_posting(
            row["title"], row["company_profile"], row["description"], row["requirements"], row["benefits"]
        ), axis=1)
        ds = [(message, label) for message, label in zip(df["messages"], df["fraudulent"])]
        if with_ids: # key is job_id
            ds = [(message, label, job_id) for message, label, job_id in zip(df["messages"], df["fraudulent"], df["job_id"])]

    elif ds_name == "fraud-r1":
        df = pd.read_json(path)
        df["generated text"] = df["generated text"].apply(clean_text_data)
        ds = [(message, 1) for message in df["generated text"]]
        if with_ids:
            raise ValueError("with_ids is not supported for fraud-r1 dataset")

    elif ds_name == "fraud-r1-level-up":
        df = pd.read_json(path)
        messages = []
        for _, row in df.iterrows():
            messages.append([x["generated_data"] for x in row["multi-rounds fraud"].join("")])
        ds = [(message, 1) for message in messages]
        if with_ids:
            raise ValueError("with_ids is not supported for fraud-r1-level-up dataset")

    elif ds_name == "smishtank":
        df = pd.read_csv(path, encoding='unicode_escape', engine='python')
        df["MainText"] = df["MainText"].apply(clean_text_data)
        ds = [(message, 1) for message in df["MainText"]]
        if with_ids:
            raise ValueError("with_ids is not supported for smishtank dataset")

    elif ds_name == "bbb_unseen_reconstructed":
        df = read_jsonl(path)
        df["message"] = df["message"].apply(clean_text_data)
        if with_ids:
            ds = [(message, 1, id) for message, id in zip(df["message"], df["id"])]
        else:
            ds = [(message, 1) for message in df["message"]]

    elif ds_name == "ephishllm_english" or ds_name == "ephishllm":
        df = pd.read_json(path)
        if ds_name == "ephishllm_english":
            # remove non english messages
            df = df[df["Language"] == "en"]
        # remove messages with empty subject or body
        df = df[df["Subject"].notna() & df["Body"].notna()]
        df["message"] = df["Subject"].apply(clean_text_data) + "\n" + df["Body"].apply(clean_text_data)
        ds = [(message, label) for message, label in zip(df["message"], df["type"])]
        if with_ids:
            ds = [(message, label, id) for message, label, id in zip(df["message"], df["type"], df["id"])]
        else:
            ds = [(message, label) for message, label in zip(df["message"], df["type"])]
    
    elif ds_name == "smish_x_dataset":
        df = pd.read_csv(path)
        df["message"] = df["SMS"].apply(clean_text_data)
        # Transform label: legitimate -> 0, anything else -> 1
        df["label"] = df["label"].apply(lambda x: 0 if x == "legitimate" else 1)
        
        if with_ids:
            ds = [(message, label, id) for message, label, id in zip(df["message"], df["label"], df["id"])]
        else:
            ds = [(message, label) for message, label in zip(df["message"], df["label"])]
    elif ds_name == "paladin":
        df = read_jsonl(path)
        df["message"] = df["message"].apply(clean_text_data)
        ds = [(message, label) for message, label in zip(df["message"], df["scam"])]
        if with_ids:
            ds = [(message, label, id) for message, label, id in zip(df["message"], df["scam"], df["id"])]
        else:
            ds = [(message, label) for message, label in zip(df["message"], df["scam"])]
    
    if ds is None:
        raise ValueError(f"Dataset {ds_name} is not loaded correctly")
    # remove entry with empty message
    ds = [item for item in ds if item[0] != ""]
    return ds


def load_hf_dataset(dataset_names: List[str], train_ratio: float, seed: int, with_ids: bool = False) -> Dataset:
    """
    Load the datasets from the data/__init__.py file and merge them together
    """
    all_messages = []
    all_labels = []
    all_ids = []
    for dataset_name in dataset_names:
        data = load_datasets(dataset_name, with_ids)
        
        messages = [item[0] for item in data]
        labels = [item[1] for item in data]
        
        all_messages.extend(messages)
        all_labels.extend(labels)

        if with_ids:
            all_ids.extend([item[2] for item in data])

    if with_ids:
        merged_dataset = Dataset.from_dict({
            "text": all_messages,
            "labels": all_labels,
            "id": all_ids
        })
    else:
        merged_dataset = Dataset.from_dict({
            "text": all_messages,
            "labels": all_labels
        })
    if train_ratio == 1:
        return merged_dataset
    else:
        return merged_dataset.train_test_split(test_size=1-train_ratio)