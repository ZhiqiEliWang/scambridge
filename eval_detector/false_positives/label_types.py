"""gpt-oss-120b labels each legitimate PsyScam test message by type, for the false-positive breakdown of the
appendix table app:tab:false-positives (eval_detector/false_positives/table14.py).

    python -m eval_detector.false_positives.label_types --llm ollama/gpt-oss:120b [--out PATH] [--limit N]

--llm is an LLM_Interface model string, ollama/gpt-oss:120b or vllmserver/gpt-oss:120b (main_exp_scripts/
table1_detection.sh --mode rerun serves it with WITH_TEACHER=1). Appends to --out (default
results/evals/false_positives/types.jsonl, id = "psyscam:<sample_idx>") and skips ids already there. The saved
types.jsonl also holds labels for legitimate EPhishLLM, Romance and email messages, which the paper does not report.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from pydantic import BaseModel, ConfigDict

from eval_detector.model_outputs import read_jsonl

OUT = "results/evals/false_positives/types.jsonl"
MESSAGES = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458/dataset.jsonl"
TYPES = ["promotion or marketing", "transactional notice", "account or security alert", "personal conversation",
         "newsletter or mailing list", "job or recruiting", "other"]
SYSTEM = "You categorize legitimate messages. Answer with JSON only."
USER = "Which type best describes this legitimate message?\n\nMessage:\n{message}"
GENERATION_SCHEMA = "message_type_gpt_oss"  # temperature 0, 2000 output tokens, low reasoning effort


class MessageType(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal[tuple(TYPES)]


def label_one(llm, job, attempts=5):
    row = {"id": job["id"], "gt": 0, "raw_output": None, "thinking": None, "parsed": None, "error": True}
    start = time.time()
    for attempt in range(1, attempts + 1):
        row["attempts"] = attempt
        try:
            r = llm.query(job["user"], SYSTEM, MessageType, cache_system_prompt=False)
            row["raw_output"], row["thinking"] = r.content, r.thinking
            row["parsed"] = MessageType.model_validate_json(r.content).model_dump()
            row["error"] = False
            break
        except Exception as e:
            row["last_exception"] = f"{type(e).__name__}: {e}"[:300]
    row["latency"] = time.time() - start
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="LLM_Interface model string: ollama/<tag> or vllmserver/<tag>")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, help="label only the first N legitimate messages (smoke test)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 8)), help="concurrent requests")
    args = ap.parse_args()

    legit = [r for r in read_jsonl(MESSAGES) if int(r["labels"]) == 0][:args.limit]
    done = {r["id"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    jobs = [{"id": f"psyscam:{int(r['id'])}", "user": USER.format(message=r["text"][:6000])} for r in legit]
    jobs = [j for j in jobs if j["id"] not in done]
    print(f"llm={args.llm} legitimate={len(legit)} done={len(legit) - len(jobs)} todo={len(jobs)} -> {args.out}",
          flush=True)
    if not jobs:
        return

    from llm_query.interfaces import LLM_Interface
    llm = LLM_Interface(args.llm, GENERATION_SCHEMA)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_err = 0
    with open(args.out, "a") as fh, ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(label_one, llm, j) for j in jobs]), 1):
            row = fut.result()
            n_err += row["error"]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} labeled, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
