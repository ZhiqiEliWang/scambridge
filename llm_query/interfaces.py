import litellm
from litellm import completion, get_supported_openai_params
import ollama
from openai import OpenAI
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from vllm.lora.request import LoRARequest
import anthropic
from anthropic import transform_schema

import os
import re
import datetime
from dataclasses import dataclass
from llm_query.generation_schemas import generation_schemas
import warnings

# Suppress LiteLLM verbose logging
os.environ["LITELLM_LOG"] = "ERROR"

from config.keys import gemini_key, openai_key, openrouter_key, anthropic_key


@dataclass
class LLM_Response:
    content: str
    thinking: str = None


def query_gemini(user_prompt, system_prompt, model, generation_schema, response_schema, cache_system_prompt: bool):
    os.environ["GEMINI_API_KEY"] = gemini_key
    if response_schema is not None:
        params = get_supported_openai_params(model)
        assert "response_format" in params
    if "pro" in model and len(system_prompt) < 8000:
        cache_system_prompt = False # gemini-x-pro only cache long system prompts
    elif "flash" in model and len(system_prompt) < 4000:
        cache_system_prompt = False # gemini-x-flash only cache long system prompts
    # litellm.set_verbose = True # for debugging
    
    # Build common arguments
    common_args = {
        "model": model,
        **generation_schemas[generation_schema]
    }
    
    if response_schema is not None:
        common_args["response_format"] = {"type": "json_object", "response_schema": response_schema.model_json_schema()}
    
    if cache_system_prompt:
        response = completion(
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
            **common_args
        )
    else: 
        response = completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            **common_args
        )
    if generation_schemas[generation_schema].get("reasoning_effort", None) != "disable":
        thinking = response.choices[0].message.reasoning_content
    else:
        thinking = None
    if response.choices[0].message.content is None:
        print("empty response, here's the full response:\n", response)
        return None
    return LLM_Response(content=response.choices[0].message.content, thinking=thinking)

def query_openai(client, user_prompt, system_prompt, model, generation_schema, response_schema):
    request_args = {
        "model": model,
        "input": user_prompt,
        "instructions": system_prompt,
        "reasoning": generation_schemas[generation_schema]["reasoning"]
    }
    
    if response_schema is not None:
        request_args["text"] = {
            "format": {
                "type": "json_schema",
                "schema": response_schema.model_json_schema(),
                "name": response_schema.__name__,
                "strict": True
            }
        }
    
    response = client.responses.create(**request_args)
    
    return LLM_Response(content=response.output_text, thinking=response.reasoning.summary)


def query_anthropic(client, user_prompt, system_prompt, model, generation_schema, response_schema):
    request_args = {
        "model": model,
        "system": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": 2048,
        **generation_schemas[generation_schema]
    }
    
    if response_schema is not None:
        # Use beta API to support json schema output
        request_args["betas"] = ["structured-outputs-2025-11-13"]
        request_args["output_format"] = {
            "type": "json_schema",
            "schema": transform_schema(response_schema),
        }
        response = client.beta.messages.create(**request_args)
    else:
        # Use regular API for unstructured output
        response = client.messages.create(**request_args)
    
    thinking = None
    text = None
    for block in response.content:
        if block.type == "thinking":
            thinking = block.thinking
        elif block.type == "text":
            text = block.text
    return LLM_Response(content=text, thinking=thinking)


def query_ollama(user_prompt, system_prompt, model, generation_schema, response_schema):
    model_keyword_supported = ["oss", "r1", "qwen3", "ministral", "llama3", "gemma3"]
    if not any(keyword in model.lower() for keyword in model_keyword_supported):
        raise NotImplementedError(f"Model {model} not supported")
    options = {
        "temperature": generation_schemas[generation_schema]["temperature"],
        "top_p": generation_schemas[generation_schema]["top_p"],
        "max_tokens": generation_schemas[generation_schema]["max_tokens"],
    }
    if generation_schemas[generation_schema].get("reasoning_effort", None) is not None:
        think_flag = generation_schemas[generation_schema]["reasoning_effort"]
    else: # default
        if "gpt-oss" in model.lower():
            think_flag = "medium"
        else:
            print(f"No reasoning effort provided for model {model}, defaulting to 'false'")
            think_flag = "false"
    
    request_args = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "think": think_flag,
        "stream": False,  # only return the final response
        "options": options
    }
    
    if response_schema is not None:
        request_args["format"] = response_schema.model_json_schema()
    
    response = ollama.chat(**request_args)
    content = response.message.content
    thinking = getattr(response.message, "thinking", None)
    return LLM_Response(content=content, thinking=thinking)


def query_vllm(llm, user_prompt, system_prompt, generation_schema, response_schema, lora_request=None, chat_template=None):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    if "reasoning" in generation_schema and not "non_reasoning" in generation_schema:
        warnings.warn(f"vllm only supports native reasoning. The parsing for reasoning traces should be handled by chat template.")

    sampling_params_args = {
        "temperature": generation_schemas[generation_schema].get("temperature", 0.7),
        "top_p": generation_schemas[generation_schema].get("top_p", 0.9),
        "max_tokens": generation_schemas[generation_schema].get("max_tokens", 4096)
    }
    
    if response_schema is not None:
        sampling_params_args["structured_outputs"] = StructuredOutputsParams(json=response_schema.model_json_schema())
    
    sampling_params = SamplingParams(**sampling_params_args)
    
    if lora_request is not None:
        outputs = llm.chat(messages=[messages], 
        sampling_params=sampling_params, 
        lora_request=lora_request, 
        use_tqdm=False, 
        chat_template=chat_template,
        chat_template_content_format="string")
    else:
        outputs = llm.chat(messages=[messages], 
        sampling_params=sampling_params, 
        use_tqdm=False, 
        chat_template=chat_template,
        chat_template_content_format="string")
    
    raw_output = outputs[0].outputs[0].text

    
    # Parse thinking tags if present (e.g., <think>...</think>)
    thinking = None
    content = raw_output
    if "<think>" in raw_output and "</think>" in raw_output:
        think_match = re.search(r"<think>(.*?)</think>", raw_output, re.DOTALL)
        if think_match:
            thinking = think_match.group(1).strip()
            content = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
    
    return LLM_Response(content=content, thinking=thinking)


class LLM_Interface:
    def __init__(self, model, generation_schema, api_base: str = None):
        litellm.suppress_debug_info = True
        litellm.set_verbose = False
        self.model = model
        self.generation_schema = generation_schema
        self.api_base = api_base
        self.vllm_model = None
        self.lora_request = None
        self.chat_template = None
        if model.startswith("openai/"):
            self.client = OpenAI(api_key=openai_key)
        elif model.startswith("openrouter/"):
            self.client = OpenAI(api_key=openrouter_key, base_url="https://openrouter.ai/api/v1")
        elif model.startswith("vllm/"):
            # set huggingface cache directory
            os.environ["HF_HOME"] = "/data/huggingface_cache"
            os.environ["VLLM_CACHE_ROOT"] = "/data/huggingface_cache"
            model_spec = model.replace("vllm/", "")
            # Format: "base_model" or "base_model::lora_adapter_path"
            if "::" in model_spec:
                base_model, lora_path = model_spec.split("::", 1)
                self.vllm_model = LLM(
                    model=base_model,
                    enable_lora=True,
                    enable_prefix_caching=True,
                    tokenizer=lora_path
                )
                self.lora_request = LoRARequest("adapter", 1, lora_path)
                # Load chat template from LoRA adapter directory
                chat_template_path = os.path.join(lora_path, "chat_template.jinja")
                with open(chat_template_path, "r") as f:
                    self.chat_template = f.read()
            else:
                self.vllm_model = LLM(model=model_spec, enable_prefix_caching=True)
        elif model.startswith("anthropic/"):
            self.client = anthropic.Anthropic(api_key=anthropic_key)
        elif model.startswith("ollama/"):
            pass # ollama is managed by the ollama library
        else:
            raise NotImplementedError(f"Model: {model} not supported")

    def __del__(self):
        if hasattr(self, 'vllm_model') and self.vllm_model is not None:
            del self.vllm_model

    def get_metadata(self):
        # model name
        model_full_name = self.model

        # generation schemas
        generation_schema = generation_schemas[self.generation_schema]

        # return dict
        return {
            "model": model_full_name,
            "generation_schema": generation_schema,
            "timestamp": datetime.datetime.now().isoformat()
        }

    def query(self, user_prompt, system_prompt, response_schema, cache_system_prompt: bool):
        litellm.enable_json_schema_validation=True
        if "gemini/" in self.model.lower():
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
                                response_schema=response_schema)
        elif "openai" in self.model.lower():
            # remove the openai prefix from the model name
            model = self.model.replace("openai/", "")
            return query_openai(self.client,
                                user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema)
        elif "anthropic" in self.model.lower():
            model = self.model.replace("anthropic/", "")
            return query_anthropic(self.client,
                                user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema)
        elif "vllm" in self.model.lower():
            return query_vllm(self.vllm_model,
                              user_prompt,
                              system_prompt,
                              generation_schema=self.generation_schema,
                              response_schema=response_schema,
                              lora_request=self.lora_request,
                              chat_template=self.chat_template)
        elif "openrouter" in self.model.lower():
            model = self.model.replace("openrouter/", "")
            return query_openai(self.client,
                                user_prompt,
                                system_prompt,
                                model,
                                generation_schema=self.generation_schema,
                                response_schema=response_schema)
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
    response = llm_interface.query(user_prompt, system_prompt, response_schema, cache_system_prompt)
    print("response:", response)
    print("response schema validation:", response_schema.model_validate_json(response))
