"""Appendix table "F1 of ScamBridge 1.7B under evasion attacks" and the F1 changes quoted in the "Threat Model and
Evasion" paragraph of the evaluation.

Paraphrasing and PT suppression: the in-domain ScamBridge 1.7B (adapter qwen3_1.7b_c8) on the PsyScam rewrites the
judge kept (same request, not a refusal), against its F1 on the original versions of those same messages.
Newer generation: the held-out ScamBridge 1.7B (qwen3_1.7b_loo_c8, EPhishLLM held out) on EPhishLLM's generation
pipeline rerun by Qwen3.6-27B, against its F1 on the original EPhishLLM English test set.

    python -m eval_detector.adversarial.table [--runs DIR]

Reads results/evals/adversarial/{preds,judge}; with --runs, a same-named file in DIR/preds or DIR/judge replaces
the saved one (column "src").
"""
import argparse
from pathlib import Path

from eval_detector.ablation.evaluate import predictions
from eval_detector.metrics import scores
from eval_detector.model_outputs import dec, read_jsonl, resolve

SAVED = Path("results/evals/adversarial")
# (attack, detector, original set, attacked set)
ROWS = [("Paraphrasing", "qwen3_1.7b_c8", "original", "paraphrase"),
        ("PT suppression", "qwen3_1.7b_c8", "original", "pt_suppression"),
        ("Newer generation", "qwen3_1.7b_loo_c8", "ephishllm", "new_llm_ephishllm")]


def judged(path):
    """ids of the rewrites the judge kept: not a refusal, and (scams) still making the same request."""
    keep = set()
    for r in read_jsonl(path):
        j = r["parsed"] or {}
        if not j.get("refusal", True) and (j.get("same_request", False) or r["gt"] == 0):
            keep.add(r["id"])
    return keep


def f1(pairs):
    return scores([g for g, _ in pairs], [p for _, p in pairs])["f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="rerun directory with preds/ (and judge/)")
    args = ap.parse_args()
    run = Path(args.runs) if args.runs else None

    def find(kind, name):
        return resolve(SAVED / kind / f"{name}.jsonl", run and run / kind)

    print("F1 of ScamBridge 1.7B under evasion attacks")
    print(f"{'Attack':<18}{'Scam/Benign':<13}{'Original':<10}{'Attacked':<10}{'dF1 (pp)':<10}src")
    for attack, det, orig_set, attack_set in ROWS:
        (p_orig, s_orig), (p_new, s_new) = find("preds", f"{det}_{orig_set}"), find("preds", f"{det}_{attack_set}")
        orig, new = predictions(p_orig), predictions(p_new)
        srcs = {s_orig, s_new}
        if orig_set == "original":  # the same messages before and after rewriting
            p_judge, s_judge = find("judge", attack_set)
            srcs.add(s_judge)
            ids = [i for i in sorted(new) if i in judged(p_judge) and i in orig]
            a, b = [orig[i] for i in ids], [new[i] for i in ids]
        else:  # two different sets of emails
            a, b = list(orig.values()), list(new.values())
        n_scam = sum(g for g, _ in b)
        print(f"{attack:<18}{f'{n_scam}/{len(b) - n_scam}':<13}{dec(f1(a)):<10}{dec(f1(b)):<10}"
              f"{100 * (f1(b) - f1(a)):<+10.1f}{'/'.join(sorted(srcs))}")


if __name__ == "__main__":
    main()
