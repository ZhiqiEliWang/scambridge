"""Evasion step 3: run ScamBridge 1.7B on the original and the attacked messages.

    python -m eval_detector.adversarial.evaluate --base-url URL --detector qwen3_1.7b_c8 \
        --sets original paraphrase pt_suppression [--attacks DIR] --out DIR [--limit N]
    python -m eval_detector.adversarial.evaluate --base-url URL --detector qwen3_1.7b_loo_c8 \
        --sets ephishllm new_llm_ephishllm ...

Sets: the PsyScam test (`original`) and its rewrites (attacks.py), the EPhishLLM English test (`ephishllm`), and
EPhishLLM's generation pipeline rerun with Qwen3.6-27B (`new_llm_ephishllm`, new_llm_ephishllm.py).
Detectors are the distillation ablation's ScamBridge adapters (eval_detector/ablation), served as LoRA adapters
by vLLM and prompted with the PT prompt: qwen3_1.7b_c8 (trained on PsyScam, in domain) and qwen3_1.7b_loo_c8
(trained on PsyScam + Romance, EPhishLLM held out). Writes <out>/<detector>_<set>.jsonl.
--limit N keeps the first N PsyScam test messages (original and rewritten alike), or the first N messages of the
EPhishLLM sets.
"""
import argparse
import asyncio
import json

from eval_detector.ablation.evaluate import SAMPLING, TESTS
from eval_detector.ablation.prompts import PT_PROMPT, SCHEMA_FEATURES, valid_answer

ATTACKS = "results/evals/adversarial/attacks"
SETS = ["original", "paraphrase", "pt_suppression", "ephishllm", "new_llm_ephishllm"]


def load_set(name, attacks):
    if name in ("original", "ephishllm"):
        path = TESTS["psyscam" if name == "original" else "ephishllm"]
        return [{"id": r["id"], "gt": int(r["label"]), "message": r["message"]} for r in map(json.loads, open(path))]
    rows = [json.loads(line) for line in open(f"{attacks}/{name}.jsonl")]
    if name == "new_llm_ephishllm":  # already filtered and judged
        return [{"id": r["id"], "gt": r["gt"], "message": r["message"]} for r in rows]
    # rewrites of the PsyScam test, in test-set order
    order = {r["id"]: i for i, r in enumerate(load_set("original", attacks))}
    rows = sorted((r for r in rows if not r["error"]), key=lambda r: order[r["id"]])
    return [{"id": r["id"], "gt": r["gt"], "message": r["raw_output"].strip()} for r in rows]


def main():
    from llm_query.vllm_chat import run_chat_jobs

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--detector", required=True, choices=["qwen3_1.7b_c8", "qwen3_1.7b_loo_c8"],
                    help="served LoRA name")
    ap.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    ap.add_argument("--attacks", default=ATTACKS, help="directory of the attack sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    first = None  # the first N PsyScam test ids, shared by the original and the rewritten messages
    if args.limit:
        first = {r["id"] for r in load_set("original", args.attacks)[:args.limit]}
    for name in args.sets:
        rows = load_set(name, args.attacks)
        if args.limit:
            rows = [r for r in rows if r["id"] in first] if name in ("original", "paraphrase", "pt_suppression") \
                else rows[:args.limit]
        jobs = [{"id": r["id"], "gt": r["gt"], "system": PT_PROMPT, "user": f"Message: {r['message']}",
                 "schema": SCHEMA_FEATURES} for r in rows]
        asyncio.run(run_chat_jobs(jobs, f"{args.out}/{args.detector}_{name}.jsonl", args.base_url, args.detector,
                                  SAMPLING, valid_answer, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
