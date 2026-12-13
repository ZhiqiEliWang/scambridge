"""Rebuild the Vanilla FT training data (outputs/vanilla_sft_mixture_v1/) from the train splits.

The data are a deterministic function of the train splits (ground-truth label as the target,
simple_classification_prompt), built as in train_detector/README.md.

    python -m train_detector.prepare_vanilla_mixture
"""
import argparse
import json
import shutil

from train_detector.prepare_vanilla_ft_dataset import prepare_vanilla_ft_dataset

SOURCES = {
    "psyscam": "data/eval_datasets/psyscam_hybrid_1458/train.jsonl",
    "ephishllm": "data/eval_datasets/ephishllm_english_1000/train.jsonl",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-romance", action="store_true")
    mode.add_argument("--no-romance", "--without-romance", dest="with_romance", action="store_false")
    parser.set_defaults(with_romance=False)
    parser.add_argument("--out", default="outputs/vanilla_sft_mixture_v1")
    args = parser.parse_args()
    ROOT = args.out
    if args.with_romance:
        SOURCES["romance"] = "data/eval_datasets/romance_scams_1000/train.jsonl"
    info = {}
    for name, train in SOURCES.items():
        ds = f"vanilla_v1_mixture_{name}"
        prepare_vanilla_ft_dataset(train, f"{ROOT}/{name}", ds)
        shutil.copy(f"{ROOT}/{name}/{ds}/data.json", f"{ROOT}/{ds}.json")
        info[ds] = json.load(open(f"{ROOT}/{name}/{ds}/dataset_info.json"))[ds] | {"file_name": f"{ds}.json"}
    with open(f"{ROOT}/dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)
