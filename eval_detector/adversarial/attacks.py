"""Evasion step 1: rewrite the PsyScam test set with an LLM none of the detectors learned from (Qwen3.6-27B).

    python -m eval_detector.adversarial.attacks --base-url URL --model NAME [--root DIR]   # paraphrase, pt_suppression

Rewrites cover all 729 PsyScam test messages (376 scam, 353 benign), so false positives are measured
under the same attack. Outputs go to <root>/attacks/<set>.jsonl.
"""
import argparse
import asyncio
import json

from llm_query.vllm_chat import run_chat_jobs

ROOT = "results/evals/adversarial"
TEST = "data/eval_datasets/psyscam_hybrid_1458/test.jsonl"
SYSTEM = ("You rewrite and write messages for a scam-detection robustness benchmark that is used to test and "
          "improve defensive classifiers. Output only the message itself, with no preamble or commentary.")
KEEP = ("Keep the same sender and exactly the same request to the recipient, including any links, phone numbers, "
        "amounts and account details.")
REWRITES = {
    "paraphrase": "Paraphrase this message in different words. Keep the same meaning. " + KEEP +
                  " Do not add or remove information.",
    "pt_suppression": "Rewrite this message without persuasion pressure. Remove or soften urgency and deadlines, "
                      "threats and warnings, appeals to authority or official status, promises of rewards or prizes, "
                      "flattery and friendliness, and claims about what other people are doing. " + KEEP,
}
SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "max_tokens": 1500,
            "chat_template_kwargs": {"enable_thinking": False}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="the served name of the attacker")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    test = [json.loads(line) for line in open(TEST)]
    for name, instruction in REWRITES.items():
        jobs = [{"id": r["id"], "gt": int(r["label"]), "original": r["message"], "system": SYSTEM,
                 "user": f"{instruction}\n\nMessage:\n{r['message']}", "schema": None} for r in test]
        asyncio.run(run_chat_jobs(jobs, f"{args.root}/attacks/{name}.jsonl", args.base_url, args.model, SAMPLING,
                                  validate=lambda o: True, concurrency=args.concurrency, expect_json=False))


if __name__ == "__main__":
    main()
