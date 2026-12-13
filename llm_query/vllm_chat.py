"""Async chat client for a vLLM OpenAI-compatible server, with resumable JSONL output.

Used for the gpt-oss-120b teacher and judge, the evasion attacker, and the ablation LoRA students.
Each request asks for JSON matching a schema (vLLM structured outputs). When the server runs a
reasoning parser, the schema applies to the answer only, as Ollama's `format` did in the paper.
"""
import asyncio
import json
import os
import time
from typing import Callable, Optional

from openai import AsyncOpenAI


def read_done(path: str, key: str = "id") -> set:
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)[key])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def parse_json(text: Optional[str]) -> Optional[dict]:
    """Parse a JSON object from model output; tolerate stray text around it."""
    if not text:
        return None
    text = text.strip()
    if "</think>" in text:  # no reasoning parser: drop the trace
        text = text.split("</think>", 1)[1].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def reasoning_of(message) -> Optional[str]:
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(message, attr, None)
        if val:
            return val
    extra = getattr(message, "model_extra", None) or {}
    return extra.get("reasoning_content") or extra.get("reasoning")


async def run_chat_jobs(
    jobs: list,
    out_path: str,
    base_url: str,
    model: str,
    sampling: dict,
    validate: Callable[[dict], bool],
    concurrency: int = 32,
    max_attempts: int = 5,
    key: str = "id",
    expect_json: bool = True,
):
    """Run chat jobs and append one JSON line per job to out_path.

    Each job is a dict with `id`, `system`, `user`, `schema` (JSON schema or None) and any extra
    fields to copy into the output row. Jobs already in out_path are skipped.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = read_done(out_path, key)
    todo = [j for j in jobs if j[key] not in done]
    print(f"[{model}] {len(done)} done, {len(todo)} to run -> {out_path}", flush=True)
    if not todo:
        return

    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    counter = {"n": 0, "err": 0}
    extra_body_base = {k: v for k, v in sampling.items() if k in ("top_k", "chat_template_kwargs")}
    std = {k: v for k, v in sampling.items() if k in ("temperature", "top_p", "max_tokens", "reasoning_effort")}

    async def one(job):
        async with sem:
            messages = []
            if job.get("system") is not None:
                messages.append({"role": "system", "content": job["system"]})
            messages.append({"role": "user", "content": job["user"]})
            row = {k: v for k, v in job.items() if k not in ("system", "user", "schema")}
            parsed, content, thinking, usage, error = None, None, None, None, True
            start = time.time()
            for attempt in range(max_attempts):
                kwargs = dict(model=model, messages=messages, **std)
                if job.get("schema") is not None:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {"name": "answer", "schema": job["schema"]},
                    }
                if extra_body_base:
                    kwargs["extra_body"] = extra_body_base
                try:
                    resp = await client.chat.completions.create(**kwargs)
                except Exception as exc:  # server hiccup: retry
                    content, thinking = None, None
                    row["last_exception"] = repr(exc)[:300]
                    await asyncio.sleep(2)
                    continue
                msg = resp.choices[0].message
                content, thinking, usage = msg.content, reasoning_of(msg), resp.usage
                row["finish_reason"] = resp.choices[0].finish_reason
                if not expect_json:  # plain-text generation: any non-empty answer counts
                    if content and content.strip():
                        error = False
                        break
                    continue
                parsed = parse_json(content)
                if parsed is not None and validate(parsed):
                    error = False
                    break
            row.update(
                raw_output=content,
                thinking=thinking,
                parsed=parsed if not error else None,
                error=error,
                attempts=attempt + 1,
                latency=time.time() - start,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
            )
            async with lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                counter["n"] += 1
                counter["err"] += int(error)
                if counter["n"] % 50 == 0 or counter["n"] == len(todo):
                    print(f"[{model}] {counter['n']}/{len(todo)} written, {counter['err']} errors", flush=True)

    await asyncio.gather(*(one(j) for j in todo))
    await client.close()
