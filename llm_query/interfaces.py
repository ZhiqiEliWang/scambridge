import litellm
from litellm import completion, get_supported_openai_params
import os
import datetime
import logging

# Suppress LiteLLM verbose logging
os.environ["LITELLM_LOG"] = "ERROR"

from config.keys import gemini_key, openai_key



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
    },
    "scam_classification_reasoning": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 4096,
        "n": 1,
        "thinking": {"type": "enabled", "budget_tokens": -1}, # -1 for dynamic thinking
    },
    "scam_classification": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 4096,
        "n": 1,
        "thinking": {"type": "disabled", "budget_tokens": 0},
    }
}

def query_gemini(user_prompt, system_prompt, model, generation_schema, cache_system_prompt: bool):
    os.environ["GEMINI_API_KEY"] = gemini_key
    params = get_supported_openai_params(model)
    assert "response_format" in params
    if cache_system_prompt:
        response = completion(
        model=model,
        messages=[
            {"role": "system",
             "content": [
                {"type": "text", 
                "text": system_prompt,
                "cache_control": {"type": "ephemeral", "ttl": "3600s"}
                }
                ]},
            {"role": "user", "content": user_prompt}
        ],
        response_format={"type": "json_object"},
        **generation_schemas[generation_schema]
    )
    else: 
        response = completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            **generation_schemas[generation_schema]
        )
    return response.choices[0].message.content


    

class LLM_Interface:
    def __init__(self, model, generation_schema):
        litellm.suppress_debug_info = True
        litellm.set_verbose = False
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

    def llm_marking(self, prompt, markers=None):
        if "gemini" in self.model.lower():
            return query_gemini(prompt, 
                                "",
                                self.model, 
                                generation_schema=self.generation_schema,
                                cache_system_prompt=False)
        else:
            raise NotImplementedError("LLM model not supported")

    def llm_synthesize_data(self, prompt):
        if "gemini" in self.model.lower():
            return query_gemini(prompt, 
                                "",
                                self.model, 
                                generation_schema=self.generation_schema,
                                cache_system_prompt=False)
        else:
            raise NotImplementedError("LLM model not supported")

    def llm_scam_classification(self, user_prompt, system_prompt, cache_system_prompt: bool):
        if "gemini" in self.model.lower():
            return query_gemini(user_prompt, 
                                system_prompt, 
                                self.model, 
                                generation_schema=self.generation_schema, 
                                cache_system_prompt=cache_system_prompt)
        else:
            raise NotImplementedError("LLM model not supported")