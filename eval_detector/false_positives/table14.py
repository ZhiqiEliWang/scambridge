"""Appendix Table 14 (false positives on the 353 legitimate PsyScam test messages, by message type), the false-positive
rate (FPR) of the Any-PT heuristic (scam if the teacher found at least one PT), the FPR by the number of PTs
ScamBridge 1.7B found, and how many messages ask the recipient to call, visit a link, or confirm details.

    python -m eval_detector.false_positives.table14 [--runs DIR]

Message types are gpt-oss-120b labels (results/evals/false_positives/types.jsonl, from
eval_detector/false_positives/label_types.py). The detectors are the in-domain ScamBridge 1.7B and the teacher with the
PT prompt; with --runs, their outputs and the message-type labels in DIR/table1 replace the saved ones.
"""
import argparse
import json
import re
from collections import defaultdict

from eval_detector.model_outputs import read_jsonl, resolve
from llm_query.templates import Features

RUNS = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
DETECTORS = {"ScamBridge 1.7B": f"{RUNS}/student-after-fine-tuning-ID_qwen3_1.7b.jsonl",
             "Teacher": f"{RUNS}/teacher-model_gpt-oss_120b.jsonl"}
TYPES = "results/evals/false_positives/types.jsonl"
PT_KEYS = list(Features.model_fields)
# message type -> table row; the caption merges job/recruiting and newsletters into Other
ROW = {"personal conversation": "Personal conversation", "transactional notice": "Transactional notice",
       "account or security alert": "Account or security alert", "promotion or marketing": "Promotion or marketing",
       "job or recruiting": "Other", "newsletter or mailing list": "Other", "other": "Other"}
TABLE_ROWS = [*dict.fromkeys(ROW.values()), "All"]
# a link to visit, a phone number or "call", or a request to confirm/verify details
CALL_TO_ACTION = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|net|gov|ly)\b|\blink\b|\bclick\b|\bvisit\b"
                            r"|\b\d{3}[-.\s)]+\d{3}[-.\s]+\d{4}\b|\bcall\b|\bconfirm|\bverif", re.I)


def pt_count(raw):
    try:
        feats = json.loads(raw)["features"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return sum(bool((feats.get(k) or "").strip()) for k in PT_KEYS)


def legit(path):
    """Legitimate test messages: sample_idx -> (flagged as scam, message text, number of PTs the detector found)."""
    return {r["sample_idx"]: (0 if r.get("error") else int(r["prediction"]), r["message"], pt_count(r["raw_output"]))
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
    path, src = resolve(TYPES, args.runs and f"{args.runs}/table1")
    if src == "rerun":  # a partial rerun (--limit) relabels only some messages; the rest keep the saved labels
        types.update(read_types(path))
    print(f"Message types: {path} ({src})")
    runs = {}
    for name, saved in DETECTORS.items():
        path, src = resolve(saved, args.runs and f"{args.runs}/table1")
        runs[name] = legit(path)
        print(f"{name}: {path} ({src})")

    print(f"\n{'Message type':<28}{'n':<6}" + "".join(f"{n:<18}" for n in DETECTORS))
    for row in TABLE_ROWS:
        groups = {name: [f for i, (f, _, _) in rows.items() if row == "All" or types[i] == row]
                  for name, rows in runs.items()}
        n = len(groups["ScamBridge 1.7B"])
        print(f"{row:<28}{n:<6}" + "".join(f"{pct(g):<18}" for g in groups.values()))

    any_pt = [int(bool(k)) for _, _, k in runs["Teacher"].values()]  # unparsed output: no PT found
    print(f"\nAny-PT heuristic (scam if the teacher found at least one PT): FPR {pct(any_pt)}")

    rows = runs["ScamBridge 1.7B"]
    by_count = defaultdict(list)
    for f, _, k in rows.values():
        if k is not None:
            by_count["<=2" if k <= 2 else "5+" if k >= 5 else str(k)].append(f)
    print("\nScamBridge 1.7B FPR by the number of PTs it found:")
    for k in ("<=2", "3", "4", "5+"):
        print(f"  {k:<4} {pct(by_count[k])}")

    fp = [m for f, m, _ in rows.values() if f]
    tn = [m for f, m, _ in rows.values() if not f]
    cta = lambda msgs: sum(bool(CALL_TO_ACTION.search(m)) for m in msgs)
    print("\nAsk to call, visit a link, or confirm details (regex over the message text):")
    print(f"  false positives: {cta(fp)}/{len(fp)}")
    print(f"  correctly classified legitimate: {cta(tn)}/{len(tn)} = {cta(tn) / len(tn):.1%}")


if __name__ == "__main__":
    main()
