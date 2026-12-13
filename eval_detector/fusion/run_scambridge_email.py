"""
Score the email corpus with a fine-tuned ScamBridge detector.

Uses the analytical PT prompt the detector was trained and evaluated with and Qwen3's sampling settings, so the
predictions are comparable to the files under results/evals/. The model is any LLM_Interface string, e.g.
ollama/qwen3_1.7b_psyscam_romance_ephishllm:latest or vllmserver/qwen3_1.7b_psyscam_romance_ephishllm:latest.

Writes the same record shape as those files (sample_idx, message, prediction, ground_truth, thinking, raw_output,
error, latency) plus source and attempts, and is resumable: completed sample_idx values in the output are skipped.

    python -m eval_detector.fusion.run_scambridge_email --llm ollama/<tag> --corpus email_corpus.jsonl --out scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, Field

from llm_query.interfaces import LLM_Interface
from eval_detector.evaluation_prompt_templates import get_pt_based_analytical_classification_prompt

# Qwen3 sampling as in scam_classification_reasoning_qwen3, with a 16384-token context and an 8192-token output cap.
# The reasoning trace and the JSON share the output budget: at 4096 a long trace leaves too few tokens for the JSON,
# which truncates mid-string, on short messages too. Dropping those records would bias the corpus.
GENERATION_SCHEMA = "scam_classification_reasoning_qwen3_email"


class EmailFeatures(BaseModel):
    # Every key optional, in this order: the response format of the runs behind Table 10
    Authority_and_Impersonation: str = ""
    Phantom_Riches: str = ""
    Fear_and_Intimidation: str = ""
    Liking: str = ""
    Urgency_and_Scarcity: str = ""
    Pretext_and_Trust: str = ""
    Reciprocity: str = ""
    Consistency: str = ""
    Social_Proof: str = ""


class EmailScore(BaseModel):
    features: EmailFeatures
    scam: int = Field(ge=0, le=1)


def score_one(llm: LLM_Interface, rec: dict, attempts: int = 2) -> dict:
    system_prompt, user_template, _ = get_pt_based_analytical_classification_prompt()
    user_prompt = user_template.format(message=rec["text"])
    out = {
        "sample_idx": rec["id"],
        "message": rec["text"],
        "ground_truth": int(rec["label"]),
        "source": rec.get("source"),
        "thinking": None,
        "raw_output": None,
        "prediction": 0,
        "error": True,
        "attempts": 0,
    }
    start = time.time()
    # Decoding is stochastic (temperature 0.6), so a retry draws a different and possibly shorter reasoning trace that
    # leaves room for complete JSON.
    for attempt in range(1, attempts + 1):
        out["attempts"] = attempt
        try:
            r = llm.query(user_prompt, system_prompt, EmailScore, cache_system_prompt=False)
            out["thinking"], out["raw_output"] = r.thinking, r.content
            out["prediction"] = int(json.loads(r.content).get("scam", 0))
            out["error"] = False
            break
        except Exception as e:
            out["raw_output"] = f"{type(e).__name__}: {e}"
    out["latency"] = time.time() - start
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True, help="LLM_Interface model string: ollama/<tag> or vllmserver/<tag>")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests (the paper: 8 per server)")
    ap.add_argument("--limit", type=int, default=None,
                    help="score an evenly spaced subset of this many emails, which keeps every source (smoke test)")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.corpus)]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]

    outp = Path(args.out)
    done: set[int] = set()
    if outp.exists():
        for line in outp.open():
            try:
                done.add(json.loads(line)["sample_idx"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"llm={args.llm} total={len(rows)} done={len(done)} todo={len(todo)} workers={args.workers}", flush=True)

    llm = LLM_Interface(args.llm, GENERATION_SCHEMA)
    n_err = 0
    start = time.time()
    with outp.open("a") as fh, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(score_one, llm, rec) for rec in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            n_err += res["error"]
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if i % 100 == 0 or i == len(todo):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(todo)} errors={n_err} {rate:.2f} emails/s, "
                      f"~{(len(todo) - i) / rate / 60:.0f} min left", flush=True)
    print(f"done. errors={n_err}")


if __name__ == "__main__":
    main()
