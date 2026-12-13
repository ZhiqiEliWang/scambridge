"""Phishpedia (Lin et al., USENIX Security 2021) on email, step 1: the brand each email claims to come from.

Phishpedia finds a webpage's brand from its logo and calls it phishing when the page's domain is not one of that
brand's legitimate domains. These emails are text, so gpt-oss-120b names the claimed brand and its official
domain from the text (the text-based brand inference KnowPhish, USENIX Security 2024, uses). run_spectrum then applies
Phishpedia's consistency check with Phishpedia's own brand -> domain reference list. Resumable by message id.

    python -m eval_detector.fusion.phishpedia_brands --llm vllmserver/gpt-oss:120b \
        --corpus email_corpus.jsonl --out phishpedia_brands.jsonl
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import BaseModel, ConfigDict

from llm_query.interfaces import LLM_Interface

SYSTEM = "You identify which organization an email presents itself as coming from. Answer with JSON only."
USER = """Which company, brand or organization does this email present itself as coming from or acting on behalf of?
- brand: its name, or "none" if the email does not claim a specific organization (for example a personal message)
- domain: that organization's official website domain, such as "paypal.com", or "" if brand is "none"

Email:
{text}"""


class Brand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brand: str
    domain: str


def read_brand(llm: LLM_Interface, rec: dict, attempts: int = 3) -> dict:
    out = {"id": rec["id"], "gt": rec["label"], "raw_output": None, "thinking": None, "parsed": None, "error": True,
           "attempts": 0}
    start = time.time()
    for attempt in range(1, attempts + 1):
        out["attempts"] = attempt
        try:
            r = llm.query(USER.format(text=rec["text"][:6000]), SYSTEM, Brand, cache_system_prompt=False)
            out["raw_output"], out["thinking"] = r.content, r.thinking
            out["parsed"] = Brand.model_validate_json(r.content).model_dump()
            out["error"] = False
            break
        except Exception as e:
            out["raw_output"] = f"{type(e).__name__}: {e}"
    out["latency"] = time.time() - start
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="LLM_Interface model string for gpt-oss-120b")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    done = {json.loads(line)["id"] for line in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in map(json.loads, open(args.corpus)) if r["id"] not in done]
    print(f"llm={args.llm} done={len(done)} todo={len(todo)}", flush=True)
    llm = LLM_Interface(args.llm, "deterministic")
    with open(args.out, "a") as fh, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(read_brand, llm, rec) for rec in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            fh.write(json.dumps(fut.result()) + "\n")
            fh.flush()
            if i % 500 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
