from litellm import completion, get_supported_openai_params, supports_response_schema
import litellm
import os

from configs import gemini_key, openai_key


generation_schemas = {
    "deterministic": {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 4096,
        "n": 1,
        "reasoning_effort" : "low"
    }
}

def query_gemini(prompt, model, markers, generation_schema="deterministic"):
    os.environ["GEMINI_API_KEY"] = gemini_key
    params = get_supported_openai_params(model)
    assert "response_format" in params
    response = completion(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        **generation_schemas[generation_schema]
    )
    return response.choices[0].message.content


def query_llm(prompt, model, markers):
    if "gemini" in model.lower():
        return query_gemini(prompt, model, markers)