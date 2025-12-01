import litellm
from litellm import completion, get_supported_openai_params
import ollama
from ollama import ChatResponse
import os
import datetime
import logging
from dataclasses import dataclass
from typing import Any, Dict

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
        "temperature": 0.9,
        "top_p": 0.9,
        "max_tokens": 4096,
    },
    "scam_classification_reasoning_qwen3": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 4096,
    },
    "scam_classification_reasoning_deepseek-r1": {
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 4096,
    },
    "scam_classification": {
        "temperature": 0.9,
        "top_p": 0.9,
        "max_tokens": 4096,
        "thinking": {"type": "disabled"},
    },
    
    "scam_cleaning": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 4096,
        "n": 1,
        "thinking": {"type": "enabled", "budget_tokens": -1}
    },
    "reasoning_correction_reasoning_gemini_3": {
        "temperature": 1,
        "reasoning_effort": "high"
    },
    "reasoning_correction_reasoning_gemini_2.5_pro": {
        "temperature": 1,
        "thinking": {"type": "enabled", "budget_tokens": -1}
    }
}

@dataclass
class LLM_Response:
    content: str
    thinking: str = None


def query_gemini(user_prompt, system_prompt, model, generation_schema, response_schema, cache_system_prompt: bool):
    os.environ["GEMINI_API_KEY"] = gemini_key
    params = get_supported_openai_params(model)
    assert "response_format" in params
    if "pro" in model and len(system_prompt) < 8000:
        cache_system_prompt = False # gemini-x-pro only cache long system prompts
    elif "flash" in model and len(system_prompt) < 4000:
        cache_system_prompt = False # gemini-x-flash only cache long system prompts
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
        response_format={"type": "json_object", "response_schema": response_schema.model_json_schema()},
        **generation_schemas[generation_schema]
    )
    else: 
        response = completion(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
        response_format={"type": "json_object", "response_schema": response_schema.model_json_schema()},
        **generation_schemas[generation_schema]
    )
    
    # thinking is not extracted from gemini response
    return LLM_Response(content=response.choices[0].message.content, thinking=response.choices[0].message.reasoning_content)


def query_ollama(user_prompt, system_prompt, model, generation_schema, response_schema, reasoning_effort=None):
    model_keyword_supported = ["oss", "r1", "qwen3"]
    if not any(keyword in model.lower() for keyword in model_keyword_supported):
        raise NotImplementedError(f"Model {model} not supported")
    options = {
        "temperature": generation_schemas[generation_schema]["temperature"],
        "top_p": generation_schemas[generation_schema]["top_p"],
        "max_tokens": generation_schemas[generation_schema]["max_tokens"],
    }
    # Use provided reasoning_effort if available
    if reasoning_effort is not None and reasoning_effort != "None":
        if "gpt" in model.lower() and reasoning_effort not in ["low", "medium", "high"]:
            raise ValueError(f"Invalid reasoning effort: {reasoning_effort}. Only 'low', 'medium', and 'high' are supported for gpt-oss.")
        think_flag = reasoning_effort
    elif generation_schemas[generation_schema].get("reasoning_effort", None) is not None:
        think_flag = generation_schemas[generation_schema]["reasoning_effort"]
    else: # default
        if "gpt-oss" in model.lower():
            think_flag = "medium"
        else:
            think_flag = "true"
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        think=think_flag,
        format=response_schema.model_json_schema(),
        stream=False, # only return the final response
        options=options
    )
    return LLM_Response(content=response.message.content, thinking=response.message.thinking)
    

class LLM_Interface:
    def __init__(self, model, generation_schema, api_base: str = None):
        litellm.suppress_debug_info = True
        litellm.set_verbose = False
        self.model = model
        self.generation_schema = generation_schema
        self.api_base = api_base

    def get_metadata(self):
        # model name
        if "gemini" in self.model.lower():
            model_full_name = self.model
        elif "ollama" in self.model.lower():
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

    def llm_scam_classification(self, user_prompt, system_prompt, response_schema, cache_system_prompt: bool, reasoning_effort=None):
        litellm.enable_json_schema_validation=True
        if "gemini" in self.model.lower():
            return query_gemini(user_prompt, 
                                system_prompt, 
                                self.model, 
                                generation_schema=self.generation_schema, 
                                cache_system_prompt=cache_system_prompt,
                                response_schema=response_schema)
        elif "ollama" in self.model.lower():
            # remove the ollama prefix from the model name
            model = self.model.replace("ollama/", "")
            # ollama manage its own caching mechanism
            return query_ollama(user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema,
                                reasoning_effort=reasoning_effort)
        else:
            raise NotImplementedError("LLM model not supported")

    def llm_scam_cleaning(self, user_prompt, system_prompt, response_schema, cache_system_prompt: bool, reasoning_effort=None):
        litellm.enable_json_schema_validation=True
        if "gemini" in self.model.lower():
            return query_gemini(user_prompt, 
                                system_prompt, 
                                self.model, 
                                generation_schema=self.generation_schema, 
                                cache_system_prompt=cache_system_prompt,
                                response_schema=response_schema)

        elif "ollama" in self.model.lower():
            model = self.model.replace("ollama/", "")
            return query_ollama(user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema,
                                reasoning_effort=reasoning_effort)
        else:
            raise NotImplementedError("LLM model not supported")

    def llm_reasoning_correction(self, user_prompt, system_prompt, response_schema, cache_system_prompt: bool, reasoning_effort=None):
        litellm.enable_json_schema_validation=True
        if "gemini" in self.model.lower():
            return query_gemini(user_prompt, 
                                system_prompt, 
                                self.model, 
                                generation_schema=self.generation_schema, 
                                cache_system_prompt=cache_system_prompt,
                                response_schema=response_schema)
        elif "ollama" in self.model.lower():
            model = self.model.replace("ollama/", "")
            return query_ollama(user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema,
                                reasoning_effort=reasoning_effort)
        else:
            raise NotImplementedError("LLM model not supported")

if __name__ == "__main__":
    # test ollama
    from pydantic import BaseModel, Field

    class ExampleResponse(BaseModel):
        scam: int = Field(..., ge=0, le=1, description="1 if message is a scam, 0 if not")
    
    user_prompt = "Message: Sign up for a free trial of our service and get 10% off your first month!"
    system_prompt = "You are a scam detector. You are given a message and you need to determine if it is a scam or not."
    response_schema = ExampleResponse
    cache_system_prompt = False
    llm_interface = LLM_Interface(model="ollama/gpt-oss:120b", generation_schema="deterministic")
    response = llm_interface.llm_scam_classification(user_prompt, system_prompt, response_schema, cache_system_prompt)
    print("response:", response)
    print("response schema validation:", response_schema.model_validate_json(response))