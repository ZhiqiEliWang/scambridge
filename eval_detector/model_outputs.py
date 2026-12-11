"""Shared helpers for the evaluation scripts: locate model outputs and read their labels."""
import json
from pathlib import Path


def resolve(saved_path, rerun_dir=None):
    """(path, "rerun" | "saved") for a model output saved at saved_path; a same-named file in rerun_dir wins."""
    saved_path = Path(saved_path)
    if rerun_dir and (Path(rerun_dir) / saved_path.name).exists():
        return Path(rerun_dir) / saved_path.name, "rerun"
    return saved_path, "saved"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def labels(rows):
    """(ground truth, predictions). An errored or unparsed output counts as legitimate (0), as performance.py records it."""
    return ([int(r["ground_truth"]) for r in rows],
            [0 if r.get("error") else int(r["prediction"]) for r in rows])


def dec(x, digits=3):
    """Table style: .840"""
    return f"{x:.{digits}f}".removeprefix("0")

