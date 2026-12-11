"""Package everything the iPhone app needs for the on-device run (run on the server, from the repo root).

    python on_device/export_bundle.py --out on_device/bundle

Writes to --out:
  prompts.json            exact system prompts, the rendered prompt templates, sampling settings
  messages_729.jsonl      the PsyScam test split (Tables 1/2), with gold label and the expected detector prompt
                          token count (Qwen3 tokenizer) so the app can check its prompt formatting
  models/*.gguf           symlinks to the paper's bf16 GGUF checkpoints in the Ollama store
The prompts.json written to on_device/bundle/ is committed; messages and models are copied with scp (data stays off git).
"""
import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from eval_detector.evaluation_prompt_templates import get_pt_based_analytical_classification_prompt  # noqa: E402
from llm_query.templates import ScamClassificationResponse  # noqa: E402

BLOBS = "/usr/share/ollama/.ollama/models/blobs"
MODELS = {  # the paper's checkpoints, as registered in Ollama (bf16, file_type 32)
    "scambridge-detector-0.6b-bf16.gguf": "sha256-a66989d331edb203c937a9cbf44b7e86c901495a3707c7e5286a025d19a8eda3",  # qwen3_0.6b_psyscam
    "scambridge-detector-1.7b-bf16.gguf": "sha256-829980d7c2e80e046b3c0a28ca4e51c45d2c2ab22946f0741c37aa31da7905f4",  # qwen3_1.7b_psyscam
    "scambridge-explainer-0.6b-bf16.gguf": "sha256-09a19e9b1be40d004d6ef1c233ce843dd5b0916fe4179481aa06feb465754b33",  # qwen3_0.6b_explainer
}
DETECTOR_TEMPLATE = ("<|im_start|>system\n\n{system}<|im_end|>\n<|im_start|>user\nMessage: {message} /think<|im_end|>\n"
                     "<|im_start|>assistant\n")
EXPLAINER_TEMPLATE = ("<|im_start|>system\n\n{system}<|im_end|>\n<|im_start|>user\n<think>{detector_thinking}</think>"
                      "{detector_json} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def explainer_prompt():
    tree = ast.parse(open("eval_explainer/run_generation.py").read())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "EXPLAINER_SYSTEM_PROMPT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default="data/eval_datasets/psyscam_hybrid_1458/test.jsonl")
    args = ap.parse_args()
    os.makedirs(f"{args.out}/models", exist_ok=True)

    prompts = {
        "detector_system": get_pt_based_analytical_classification_prompt()[0],
        "explainer_system": explainer_prompt(),
        "detector_template": DETECTOR_TEMPLATE,
        "explainer_template": EXPLAINER_TEMPLATE,
        "detector_json_schema": ScamClassificationResponse.model_json_schema(),
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "n_ctx": 4096, "stop": ["<|im_end|>"],
                     "max_new_tokens_detector": 3072, "max_new_tokens_explainer": 512},
        "notes": "Templates reproduce Ollama's rendering of the Modelfile TEMPLATE with think=true (detector) and "
                 "think=false (explainer); explainer prompt token counts match Ollama exactly. Detector: generate the "
                 "<think> trace freely, then the JSON answer (constrain it with a lazy grammar triggered by '</think>', "
                 "or parse and retry up to 5 times as the paper's evaluator does).",
    }
    for d in (args.out, "on_device/bundle"):
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/prompts.json", "w") as f:
            json.dump(prompts, f, indent=1, ensure_ascii=False)

    os.environ.setdefault("HF_HOME", "/data/huggingface")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    n = 0
    with open(f"{args.out}/messages_729.jsonl", "w") as out:
        for line in open(args.test):
            r = json.loads(line)
            prompt = DETECTOR_TEMPLATE.format(system=prompts["detector_system"], message=r["message"])
            out.write(json.dumps({"id": r["id"], "label": int(r["label"]), "message": r["message"],
                                  "expected_detector_prompt_tokens": len(tok.encode(prompt))}, ensure_ascii=False) + "\n")
            n += 1
    for name, blob in MODELS.items():
        link = f"{args.out}/models/{name}"
        if not os.path.islink(link):
            os.symlink(f"{BLOBS}/{blob}", link)
    print(f"wrote {args.out}: prompts.json, messages_729.jsonl ({n} messages), models/ ({len(MODELS)} GGUF links)")


if __name__ == "__main__":
    main()
