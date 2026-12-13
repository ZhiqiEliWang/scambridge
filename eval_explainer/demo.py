"""Classify one message from stdin and explain the detector's decision."""

import sys

from eval_detector.evaluation_prompt_templates import get_template
from eval_explainer.run_generation import explain_prediction
from llm_query.interfaces import LLM_Interface
from llm_query.response_handlers import handle_response_with_pydantic


def main(message, detector_model, explainer_model):
    system, prompt, schema = get_template("pt_based_analytical_classification_prompt")
    detector = LLM_Interface(model=detector_model, generation_schema="scam_classification_reasoning_qwen3")
    print("Classifying message...", flush=True)
    response = detector.query(prompt.format(message=message), system, response_schema=schema, cache_system_prompt=False)
    if not response or not response.content:
        sys.exit("Detector returned no prediction. Try again with a shorter message.")
    result = handle_response_with_pydantic(schema, response.content)
    if "error" in result or result["scam"] not in (0, 1):
        sys.exit("Detector returned an invalid prediction. Try the example in the README.")

    print("Prediction:", "scam" if result["scam"] else "legitimate", flush=True)
    explainer = LLM_Interface(model=explainer_model, generation_schema="explainer_qwen3")
    explanation = explain_prediction(explainer, response.thinking, response.content)
    if not explanation or not explanation.strip():
        sys.exit("Explainer returned no text. Check the Ollama log and try again.")
    print("Explanation:")
    print(explanation.strip())


if __name__ == "__main__":
    main(sys.stdin.read(), *sys.argv[1:])
