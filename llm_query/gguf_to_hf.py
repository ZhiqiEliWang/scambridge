"""Turn a bf16 GGUF checkpoint into a Hugging Face checkpoint that vLLM can serve.

vLLM 0.28 cannot start from a local GGUF file, and one released checkpoint (deepseek-r1_1.5b_psyscam) exists only as
GGUF. Its tensors are bf16, so the conversion is lossless; model config, tokenizer and generation config come from the
base model the checkpoint was fine-tuned from.

    python llm_query/gguf_to_hf.py <dir with model.gguf> <base model repo> <output dir>
"""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

gguf_dir, base, out = sys.argv[1:4]
weights = AutoModelForCausalLM.from_pretrained(gguf_dir, gguf_file="model.gguf", dtype=torch.bfloat16).state_dict()
model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(base), dtype=torch.bfloat16)
model.load_state_dict(weights, strict=True)
model.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
GenerationConfig.from_pretrained(base).save_pretrained(out)
print(f"wrote {Path(out)}")
