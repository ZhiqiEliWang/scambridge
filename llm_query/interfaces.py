from litellm import completion, get_supported_openai_params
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


    

class LLM_Interface:
    def __init__(self, model, generation_schema="deterministic"):
        self.model = model
        self.generation_schema = generation_schema

    def get_metadata(self):
        # model name
        if "gemini" in self.model.lower():
            model_full_name = self.model
        elif "openai" in self.model.lower():
            raise NotImplementedError

        # generation schemas
        generation_schema = self.generation_schemas[generation_schema]

        # return dict
        return {
            "model": model_full_name,
            "generation_schema": generation_schema
        }

    def llm_marking(self, prompt, markers):
        if "gemini" in self.model.lower():
            return query_gemini(prompt, self.model, markers)
        else:
            raise NotImplementedError("LLM model not supported")
