"""Score a test set with one ablation LoRA adapter served by vLLM (main_exp_scripts/lib/serve.sh: serve_lora).

    python -m eval_detector.ablation.evaluate --base-url URL --adapter qwen3_0.6b_loo_c8 --test ephishllm --out FILE

The adapter is named qwen3_<size>_<condition>; held-out adapters (loo_*) are trained on PsyScam + Romance. Each
condition is evaluated with the system prompt and answer schema it was trained with. Sampling follows the paper's
student schema `scam_classification_reasoning_qwen3`: temperature 0.6, top_p 0.95, top_k 20, max 4096 new tokens.
A message whose answer fails to parse 5 times counts as benign, as in eval_detector/performance.py.
Resumable: messages already in FILE are skipped.
"""
import argparse
import asyncio
import json

from eval_detector.ablation.prompts import CONDITIONS, valid_answer

TESTS = {"psyscam": "data/eval_datasets/psyscam_hybrid_1458/test.jsonl",
         "ephishllm": "data/eval_datasets/ephishllm_english_1000/test.jsonl"}
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}


def condition(adapter):
    """qwen3_0.6b_loo_c8 -> c8"""
    return adapter.split("_", 2)[2].removeprefix("loo_")


def predictions(path):
    """{id: (ground truth, prediction)} of a run_chat_jobs output; an unparsed answer counts as benign (0)."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = (int(r["gt"]), 0 if r["error"] else int(r["parsed"]["scam"]))
    return out


def main():
    from llm_query.vllm_chat import run_chat_jobs

    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--adapter", required=True, help="served LoRA name, e.g. qwen3_0.6b_loo_c8")
    ap.add_argument("--test", choices=sorted(TESTS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="score only the first N test messages")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    system, schema = CONDITIONS[condition(args.adapter)]
    test = [json.loads(line) for line in open(TESTS[args.test])][:args.limit]
    jobs = [{"id": r["id"], "gt": int(r["label"]), "system": system,
             "user": f"Message: {r['message']}", "schema": schema} for r in test]
    asyncio.run(run_chat_jobs(jobs, args.out, args.base_url, args.adapter, SAMPLING, valid_answer,
                              concurrency=args.concurrency))


if __name__ == "__main__":
    main()
