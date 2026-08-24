"""
Score the email corpus with a fine-tuned SPADE detector served by Ollama.

Uses the same analytical PT prompt and the same Qwen3 generation settings the
detector was trained and evaluated with, so the resulting predictions are
comparable to the existing prediction files under results/evals/.

Writes the same record shape as those files
(sample_idx, message, prediction, ground_truth, thinking, raw_output, error)
and is resumable: completed sample_idx values in the output are skipped.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from llm_query.templates import apply_scam_classification_template_analytical

DEFAULT_ENDPOINT = "http://localhost:11434"

# Matches generation_schemas["scam_classification_reasoning_qwen3"], with the
# context raised. Ollama's default 4096-token context covers input + reasoning +
# JSON output; on long emails the JSON gets truncated mid-string and the record
# is lost. Because truncation correlates with message length, dropping those
# records would bias the corpus, so we give the model room instead.
OPTIONS = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    # The reasoning trace and the JSON share this budget. At 4096 a long trace
    # leaves too few tokens for the JSON and it truncates mid-string; that hit
    # short messages too, so it is an output cap, not an input-context problem.
    "num_predict": 8192,
    "num_ctx": 16384,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "features": {
            "type": "object",
            "properties": {
                k: {"type": "string"}
                for k in [
                    "Authority_and_Impersonation", "Phantom_Riches",
                    "Fear_and_Intimidation", "Liking", "Urgency_and_Scarcity",
                    "Pretext_and_Trust", "Reciprocity", "Consistency", "Social_Proof",
                ]
            },
        },
        "scam": {"type": "integer", "minimum": 0, "maximum": 1},
    },
    "required": ["features", "scam"],
}

_write_lock = threading.Lock()


def score_one(
    rec: dict,
    model: str,
    timeout: int,
    endpoint: str = DEFAULT_ENDPOINT,
    attempts: int = 2,
) -> dict:
    system_prompt, user_prompt, _ = apply_scam_classification_template_analytical(
        rec["text"], pt_step=True
    )
    out = {
        "sample_idx": rec["id"],
        "message": rec["text"],
        "ground_truth": int(rec["label"]),
        "source": rec.get("source"),
        "thinking": None,
        "raw_output": None,
        "prediction": 0,
        "error": False,
        "attempts": 0,
    }
    last_err = None
    # Decoding is stochastic (temperature 0.6), so a retry draws a different and
    # possibly shorter reasoning trace that leaves room for complete JSON.
    for attempt in range(1, attempts + 1):
        out["attempts"] = attempt
        try:
            r = requests.post(
                endpoint.rstrip("/") + "/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "format": SCHEMA,
                    "options": OPTIONS,
                },
                timeout=timeout,
            )
            r.raise_for_status()
            body = r.json()["message"]
            content = body.get("content") or ""
            out["thinking"] = body.get("thinking")
            out["raw_output"] = content
            out["prediction"] = int(json.loads(content).get("scam", 0))
            out["error"] = False
            return out
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
    out["error"] = True
    out["raw_output"] = last_err
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3_1.7b_psyscam_romance_ephishllm:latest")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--endpoints", default=DEFAULT_ENDPOINT,
                    help="comma-separated Ollama base URLs; requests round-robin across them")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.corpus)]
    if args.limit:
        rows = rows[: args.limit]

    done: set[int] = set()
    outp = Path(args.out)
    if outp.exists():
        for line in outp.open():
            try:
                done.add(json.loads(line)["sample_idx"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"model={args.model} total={len(rows)} done={len(done)} todo={len(todo)}")

    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    print(f"endpoints={endpoints} workers={args.workers}")

    def work(item):
        i, rec = item
        return score_one(rec, args.model, args.timeout, endpoints[i % len(endpoints)])

    n_err = 0
    with outp.open("a") as fh, ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(work, enumerate(todo)), 1):
            n_err += bool(res["error"])
            with _write_lock:
                fh.write(json.dumps(res) + "\n")
                fh.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)} errors={n_err}", flush=True)
    print(f"done. errors={n_err}")


if __name__ == "__main__":
    main()
