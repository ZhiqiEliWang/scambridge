"""Appendix Table 14 (false positives on the 353 legitimate PsyScam test messages, by message type), the false-positive
rate (FPR) of the Any-PT heuristic (scam if the teacher found at least one PT), and the FPR by the number of PTs
ScamBridge 1.7B found.

    python -m eval_detector.false_positives.table14 [--runs DIR]

Message types are gpt-oss-120b labels (results/evals/false_positives/types.jsonl, from
eval_detector/false_positives/label_types.py). The detectors are the in-domain ScamBridge 1.7B and the teacher with the
PT prompt; with --runs, their outputs and the message-type labels in DIR/table1 replace the saved ones.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval_detector.model_outputs import read_jsonl, resolve
from llm_query.templates import Features

RUNS = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
DETECTORS = {"ScamBridge 1.7B": f"{RUNS}/student-after-fine-tuning-ID_qwen3_1.7b.jsonl",
             "Teacher": f"{RUNS}/teacher-model_gpt-oss_120b.jsonl"}
TYPES = Path("results/evals/false_positives/types.jsonl")
PT_KEYS = list(Features.model_fields)
# message type -> table row; the caption merges job/recruiting and newsletters into Other
ROW = {"personal conversation": "Personal conversation", "transactional notice": "Transactional notice",
       "account or security alert": "Account or security alert", "promotion or marketing": "Promotion or marketing",
       "job or recruiting": "Other", "newsletter or mailing list": "Other", "other": "Other"}
TABLE_ROWS = [*dict.fromkeys(ROW.values()), "All"]


def pt_count(raw):
    try:
        feats = json.loads(raw)["features"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return sum(bool((feats.get(k) or "").strip()) for k in PT_KEYS)


def legit(path):
    """Legitimate test messages: sample_idx -> (flagged as scam, number of PTs the detector found)."""
    return {r["sample_idx"]: (0 if r.get("error") else int(r["prediction"]), pt_count(r["raw_output"]))
            for r in read_jsonl(path) if int(r["ground_truth"]) == 0}


def read_types(path):
    """sample_idx -> table row of the message type"""
    return {int(r["id"].split(":", 1)[1]): ROW[(r["parsed"] or {}).get("type", "other")]
            for r in read_jsonl(path) if r["id"].startswith("psyscam:")}


def pct(flags):
    return f"{sum(flags) / len(flags):.1%} ({sum(flags)}/{len(flags)})" if flags else "--"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="rerun root (outputs/runs by default); its table1/ outputs replace the saved ones")
    args = ap.parse_args()

    types = read_types(TYPES)
    rerun_dir = Path(args.runs) / "table1" if args.runs else None
    path = resolve(TYPES, rerun_dir)
    if path != TYPES:  # a partial rerun (--limit) relabels only some messages; the rest keep the saved labels
        types.update(read_types(path))
    runs = {name: legit(resolve(saved, rerun_dir)) for name, saved in DETECTORS.items()}

    print(f"\n{'Message type':<28}{'n':<6}" + "".join(f"{n:<18}" for n in DETECTORS))
    for row in TABLE_ROWS:
        groups = {name: [f for i, (f, _) in rows.items() if row == "All" or types[i] == row]
                  for name, rows in runs.items()}
        n = len(groups["ScamBridge 1.7B"])
        print(f"{row:<28}{n:<6}" + "".join(f"{pct(g):<18}" for g in groups.values()))

    any_pt = [int(bool(k)) for _, k in runs["Teacher"].values()]  # unparsed output: no PT found
    print(f"\nAny-PT heuristic (scam if the teacher found at least one PT): FPR {pct(any_pt)}")

    rows = runs["ScamBridge 1.7B"]
    by_count = defaultdict(list)
    for f, k in rows.values():
        if k is not None:
            by_count["<=2" if k <= 2 else "5+" if k >= 5 else str(k)].append(f)
    print("\nScamBridge 1.7B FPR by the number of PTs it found:")
    for k in ("<=2", "3", "4", "5+"):
        print(f"  {k:<4} {pct(by_count[k])}")


if __name__ == "__main__":
    main()
