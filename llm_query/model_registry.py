"""Resolve the Ollama tags used in config/evals to released checkpoints and serving settings.

Used by main_exp_scripts/lib/serve.sh:
    python -m llm_query.model_registry resolve <tag>
        prints bash assignments describing where the model comes from and how vLLM serves it
    python -m llm_query.model_registry make-config <config.yaml> <output_dir> <ollama|vllm> [name-regex]
        writes the configs to run under <output_dir> and prints "<tag>\t<config name>" per model
"""
import os
import re
import shlex
import sys
from pathlib import Path

from omegaconf import OmegaConf

HF_USER = "ZhiqiEliWang"
TEMPLATES = Path(__file__).parent / "chat_templates"

# Ollama library models (zero-shot baselines and the teacher) -> Hugging Face repo with the same
# weights. Gemma and Llama come from ungated mirrors so that no license approval is needed.
BASE_MODELS = {
    "qwen3:0.6b-fp16": ("Qwen/Qwen3-0.6B", "qwen3"),
    "qwen3:1.7b-fp16": ("Qwen/Qwen3-1.7B", "qwen3"),
    "deepseek-r1:1.5b-qwen-distill-fp16": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "deepseek_r1"),
    "gemma3:1b-it-fp16": ("unsloth/gemma-3-1b-it", "gemma3"),
    "llama3.2:1b-instruct-fp16": ("unsloth/Llama-3.2-1B-Instruct", "llama3_base"),
    "gpt-oss:120b": ("openai/gpt-oss-120b", "gpt_oss"),
}

# Our checkpoints: HF repo ZhiqiEliWang/<tag without :latest>, family from the name prefix.
CHECKPOINT_FAMILIES = [
    ("qwen3_", "qwen3"),
    ("ds_r1_", "deepseek_r1"),
    ("deepseek-r1_", "deepseek_r1"),
    ("gemma3_", "gemma3"),
    ("llama3.2_", "llama3"),
]

# Checkpoints released only as GGUF (their merged safetensors were lost): vLLM loads the GGUF
# with the base model's tokenizer.
GGUF_ONLY = {"deepseek-r1_1.5b_psyscam": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"}

# family -> (chat template mirroring the Ollama template, vLLM reasoning parser)
# Gemma3 and Llama3.2 tokenizers have no think tokens, so their traces are split client-side.
FAMILIES = {
    "qwen3": ("qwen3.jinja", "qwen3"),
    "deepseek_r1": ("deepseek_r1.jinja", "deepseek_r1"),
    "gemma3": ("gemma3.jinja", None),
    "llama3": ("llama3.jinja", None),
    "llama3_base": ("llama3_base.jinja", None),
    "gpt_oss": (None, "openai_gptoss"),
}

TEACHER = "gpt-oss:120b"
API_PREFIXES = ("openai/", "gemini/", "anthropic/", "openrouter/")


def resolve(tag: str) -> dict:
    if tag in BASE_MODELS:
        repo, family = BASE_MODELS[tag]
        source = "ollama-library"
    else:
        name = tag.removesuffix(":latest")
        family = next((f for prefix, f in CHECKPOINT_FAMILIES if name.startswith(prefix)), None)
        if family is None:
            raise SystemExit(f"unknown model tag: {tag}")
        repo, source = f"{HF_USER}/{name}", "hf"
    template, parser = FAMILIES[family]
    # JSON-constrained outputs without free whitespace: with it, small models can loop on newlines inside the JSON
    # until max_tokens (Ollama's llama.cpp grammar allows at most two newlines and 20 spaces between tokens)
    vllm_args = ["--served-model-name", tag, "--structured-outputs-config", '{"backend": "xgrammar", "disable_any_whitespace": true}']
    if template:
        vllm_args += ["--chat-template", str(TEMPLATES / template)]
    if parser:
        vllm_args += ["--reasoning-parser", parser]
    if family == "gpt_oss":
        vllm_args += ["--max-model-len", "16384"]
    name = tag.removesuffix(":latest")
    return {
        "M_SOURCE": source,
        "M_REPO": repo,
        "M_NAME": name,
        "M_GGUF_ONLY": "1" if name in GGUF_ONLY else "0",
        "M_BASE": GGUF_ONLY.get(name, ""),
        "M_INLINE_REASONING": "0" if parser else "1",
        "M_VLLM_ARGS": vllm_args,
    }


def make_config(config: str, output_dir: str, backend: str, regex: str = "") -> list:
    """Write the config(s) for one rerun and return (tag, config name) per model to serve.

    Keeps the config's local models (Ollama tags) matching `regex`; the teacher only with
    WITH_TEACHER=1, commercial API models only with WITH_API=1. With vLLM every model gets
    its own config, since one server serves one model.
    """
    cfg = OmegaConf.load(Path("config/evals") / config)
    with_teacher = os.environ.get("WITH_TEACHER") == "1"
    with_api = os.environ.get("WITH_API") == "1"
    models, skipped = [], []
    for m in cfg.models:
        if regex and not re.search(regex, m.name):
            continue
        is_api = m.llm.startswith(API_PREFIXES)
        is_teacher = m.llm == f"ollama/{TEACHER}"
        if (is_api and not with_api) or (is_teacher and not with_teacher):
            skipped.append(m.name)
            continue
        models.append(m)
    for name in skipped:
        print(f"skipping {name} (saved outputs are used; set WITH_TEACHER=1 / WITH_API=1 to rerun)",
              file=sys.stderr)

    cfg.output_directory = output_dir
    cfg.precision_recall_plane = False
    cfg.num_workers = int(os.environ.get("WORKERS", "8"))
    if os.environ.get("LIMIT"):
        cfg.limit = int(os.environ["LIMIT"])

    groups = {}  # tag -> models served by it ("" for API models, which need no server)
    for m in models:
        tag = m.llm.removeprefix("ollama/") if m.llm.startswith("ollama/") else ""
        if tag and backend == "vllm":
            m.llm = f"vllmserver/{tag}"
        groups.setdefault(tag, []).append(m)

    runs = []
    if backend == "ollama":
        cfg.models = models
        OmegaConf.save(cfg, Path(output_dir) / "run_config.yaml")
        runs = [(tag, "run_config") for tag in groups]
    else:
        for i, (tag, group) in enumerate(groups.items()):
            cfg.models = group
            OmegaConf.save(cfg, Path(output_dir) / f"run_config_{i}.yaml")
            runs.append((tag, f"run_config_{i}"))
    return runs


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "resolve":
        for key, value in resolve(args[0]).items():
            if isinstance(value, list):
                print(f"{key}=({shlex.join(value)})")
            else:
                print(f"{key}={shlex.quote(value)}")
    elif cmd == "make-config":
        Path(args[1]).mkdir(parents=True, exist_ok=True)
        for tag, name in make_config(*args):
            print(f"{tag or '-'}\t{name}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
