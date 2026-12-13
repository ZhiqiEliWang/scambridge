"""Teacher runs for the ablation conditions whose training targets the paper's teacher outputs do not cover:
gpt-oss-120b on a vLLM server, on the PsyScam or Romance training split.

    python -m eval_detector.ablation.teacher --run generic --base-url URL --model NAME --out-dir DIR   # C3
    python -m eval_detector.ablation.teacher --run norules [--dataset romance] ...                     # C7, loo_c7

Writes <out-dir>/<run>.jsonl (PsyScam) or <out-dir>/<run>_romance.jsonl, which build_datasets.py reads.
Sampling follows the paper's teacher schema `scam_classification_reasoning` (temperature 0.9, top_p 0.9,
reasoning on); Ollama's default gpt-oss reasoning level is medium.
"""
import argparse
import asyncio
import json

from data import WITH_ROMANCE
from eval_detector.ablation.build_datasets import ROMANCE_TRAIN, TEACHER_DIR, TRAIN
from eval_detector.ablation.prompts import TEACHER_RUNS, valid_answer
from llm_query.vllm_chat import run_chat_jobs

SAMPLING = {"temperature": 0.9, "top_p": 0.9, "max_tokens": 12000, "reasoning_effort": "medium"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=sorted(TEACHER_RUNS), required=True)
    ap.add_argument("--dataset", choices=["psyscam", "romance"] if WITH_ROMANCE else ["psyscam"], default="psyscam",
                    help="romance: the Romance training split of the held-out (EPhishLLM) setting")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="the served name of gpt-oss-120b")
    ap.add_argument("--out-dir", default=TEACHER_DIR)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    system, schema = TEACHER_RUNS[args.run]
    train = TRAIN if args.dataset == "psyscam" else ROMANCE_TRAIN
    suffix = "" if args.dataset == "psyscam" else f"_{args.dataset}"
    jobs = []
    for line in open(train):
        r = json.loads(line)
        jobs.append({"id": r["id"], "gt": int(r["label"]), "system": system,
                     "user": f"Message: {r['message']}", "schema": schema})
    asyncio.run(run_chat_jobs(jobs, f"{args.out_dir}/{args.run}{suffix}.jsonl", args.base_url, args.model,
                              SAMPLING, valid_answer, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
