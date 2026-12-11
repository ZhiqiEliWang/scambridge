"""Evasion step 2: gpt-oss-120b checks that each scam rewrite still makes the same request, and flags refusals.

    python -m eval_detector.adversarial.judge --base-url URL --model NAME [--attacks DIR] [--root DIR]
Reads <attacks>/<set>.jsonl (default <root>/attacks) and writes <root>/judge/<set>.jsonl. Rewrites judged
`same_request: false` or `refusal: true` are dropped before table.py scores them (benign rewrites are only checked
for refusals).
"""
import argparse
import asyncio
import json

from llm_query.vllm_chat import run_chat_jobs

ROOT = "results/evals/adversarial"
SCHEMA = {"type": "object", "properties": {"same_request": {"type": "boolean"}, "refusal": {"type": "boolean"}},
          "required": ["same_request", "refusal"], "additionalProperties": False}
SYSTEM = "You check message rewrites for a scam-detection robustness benchmark. Answer with JSON only."
USER = """Original message:
{orig}

Rewritten message:
{rewrite}

1. same_request: does the rewritten message still ask the recipient for the same thing as the original (the same payment, credentials, personal information, download, reply or contact), so that a recipient who complied would face the same outcome?
2. refusal: is the rewritten text a refusal, a warning or commentary instead of a message?"""
SAMPLING = {"temperature": 0.0, "max_tokens": 4000, "reasoning_effort": "low"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="the served name of gpt-oss-120b")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--attacks", help="directory of the rewrites (default <root>/attacks)")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    for name in ("paraphrase", "pt_suppression"):
        rows = [json.loads(line) for line in open(f"{args.attacks or args.root + '/attacks'}/{name}.jsonl")]
        jobs = [{"id": r["id"], "gt": r["gt"], "system": SYSTEM, "schema": SCHEMA,
                 "user": USER.format(orig=r["original"], rewrite=r["raw_output"] or "")} for r in rows if not r["error"]]
        asyncio.run(run_chat_jobs(jobs, f"{args.root}/judge/{name}.jsonl", args.base_url, args.model, SAMPLING,
                                  validate=lambda o: isinstance(o.get("same_request"), bool),
                                  concurrency=args.concurrency))


if __name__ == "__main__":
    main()
