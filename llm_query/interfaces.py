from litellm import completion, get_supported_openai_params
import litellm
import os
import datetime

from configs import gemini_key, openai_key


generation_schemas = {
    "deterministic": {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 4096,
        "n": 1,
        "reasoning_effort" : "low",
    },
    "diverse": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 4096,
        "n": 1,
        "reasoning_effort" : "low",
    }
}

def query_gemini(prompt, model, markers, generation_schema):
    os.environ["GEMINI_API_KEY"] = gemini_key
    params = get_supported_openai_params(model)
    assert "response_format" in params
    response = completion(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        **generation_schemas[generation_schema]
    )
    return response.choices[0].message.content


    

class LLM_Interface:
    def __init__(self, model, generation_schema):
        self.model = model
        self.generation_schema = generation_schema

    def get_metadata(self):
        # model name
        if "gemini" in self.model.lower():
            model_full_name = self.model
        elif "openai" in self.model.lower():
            raise NotImplementedError

        # generation schemas
        generation_schema = generation_schemas[self.generation_schema]

        # return dict
        return {
            "model": model_full_name,
            "generation_schema": generation_schema,
            "timestamp": datetime.datetime.now().isoformat()
        }

    def llm_marking(self, prompt, markers):
        if "gemini" in self.model.lower():
            return query_gemini(prompt, 
                                self.model, 
                                markers, 
                                generation_schema=self.generation_schema)
        else:
            raise NotImplementedError("LLM model not supported")

    def llm_synthesize_data(self, prompt):
        if "gemini" in self.model.lower():
            return query_gemini(prompt, 
                                self.model, 
                                markers=None, 
                                generation_schema=self.generation_schema)
        else:
            raise NotImplementedError("LLM model not supported")