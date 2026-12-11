"""Rebuild the Vanilla FT training data (data/fine_tuning_data/vanilla_sft_mixture_v1/) from the train splits.

The data are a deterministic function of the train splits (ground-truth label as the target,
simple_classification_prompt), built as in train_detector/README.md.

    python -m train_detector.prepare_vanilla_mixture
"""
import json
import shutil

from train_detector.prepare_vanilla_ft_dataset import prepare_vanilla_ft_dataset

ROOT = "data/fine_tuning_data/vanilla_sft_mixture_v1"
SOURCES = {
    "psyscam": "data/eval_datasets/psyscam_hybrid_1458/train.jsonl",
    "romance": "data/eval_datasets/romance_scams_1000/train.jsonl",
    "ephishllm": "data/eval_datasets/ephishllm_english_1000/train.jsonl",
}

if __name__ == "__main__":
    info = {}
    for name, train in SOURCES.items():
        ds = f"vanilla_v1_mixture_{name}"
        prepare_vanilla_ft_dataset(train, f"{ROOT}/{name}", ds)
        shutil.copy(f"{ROOT}/{name}/{ds}/data.json", f"{ROOT}/{ds}.json")
        info[ds] = json.load(open(f"{ROOT}/{name}/{ds}/dataset_info.json"))[ds] | {"file_name": f"{ds}.json"}
    with open(f"{ROOT}/dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)
