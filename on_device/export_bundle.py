"""Package the iPhone benchmark after running the detector and explainer demo.

    python on_device/export_bundle.py --out outputs/ios_bundle
"""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import sys

from tokenizers import Tokenizer

sys.path.insert(0, os.getcwd())
from eval_detector.evaluation_prompt_templates import get_pt_based_analytical_classification_prompt  # noqa: E402
from llm_query.templates import ScamClassificationResponse  # noqa: E402

TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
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
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--blobs", type=Path, default=Path(os.environ.get("MODELS_DIR", "models")) / "ollama/blobs",
                    help="Ollama blob directory containing the released GGUF files")
    ap.add_argument("--test", default="data/eval_datasets/psyscam_hybrid_1458/test.jsonl")
    args = ap.parse_args()
    models = {}
    for name, blob in MODELS.items():
        source = (args.blobs / blob).resolve()
        if source.is_file():
            models[name] = source
        elif "0.6b" in name:
            ap.error(f"Missing {name} in {args.blobs}. Run the README demo first or pass --blobs DIR.")

    tok = Tokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision=TOKENIZER_REVISION)
    (args.out / "models").mkdir(parents=True, exist_ok=True)
    grammar = Path("on_device/bundle/detector_answer.gbnf")
    if args.out.resolve() != grammar.parent.resolve():
        shutil.copyfile(grammar, args.out / grammar.name)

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
    with (args.out / "prompts.json").open("w") as f:
        json.dump(prompts, f, indent=1, ensure_ascii=False)

    n = 0
    with open(args.test) as test, (args.out / "messages_729.jsonl").open("w") as out:
        for line in test:
            r = json.loads(line)
            prompt = DETECTOR_TEMPLATE.format(system=prompts["detector_system"], message=r["message"])
            out.write(json.dumps({"id": r["id"], "label": int(r["label"]), "message": r["message"],
                                  "expected_detector_prompt_tokens": len(tok.encode(prompt).ids)}, ensure_ascii=False) + "\n")
            n += 1
    for name, source in models.items():
        link = args.out / "models" / name
        if link.is_symlink() and not link.exists():
            link.unlink()
        if link.resolve() != source:
            link.symlink_to(source)
    print(f"Wrote {n} messages, prompts, grammar and {len(models)} GGUF links to {args.out}")


if __name__ == "__main__":
    main()
