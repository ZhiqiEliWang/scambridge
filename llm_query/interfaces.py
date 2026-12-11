import logging
import os
import re
import datetime
import importlib
from dataclasses import dataclass
from llm_query.generation_schemas import generation_schemas
import warnings

# Suppress LiteLLM verbose logging and the per-request log lines of the HTTP clients
os.environ["LITELLM_LOG"] = "ERROR"
logging.getLogger("httpx").setLevel(logging.WARNING)


def _api_key(name: str) -> str:
    """API key from the environment (e.g. OPENAI_API_KEY), else from config/keys.py, else empty.

    Only the commercial-model baselines need keys; local Ollama and vLLM runs do not.
    """
    env = os.environ.get(f"{name.upper()}_API_KEY")
    if env:
        return env
    try:
        keys = importlib.import_module("config.keys")
    except ImportError:
        return ""
    return getattr(keys, f"{name}_key", "")


gemini_key = _api_key("gemini")
openai_key = _api_key("openai")
openrouter_key = _api_key("openrouter")
anthropic_key = _api_key("anthropic")


@dataclass
class LLM_Response:
    content: str
    thinking: str = None


def query_gemini(user_prompt, system_prompt, model, generation_schema, response_schema, cache_system_prompt: bool):
    from litellm import completion, get_supported_openai_params
    os.environ["GEMINI_API_KEY"] = gemini_key
    if response_schema is not None:
        params = get_supported_openai_params(model)
        assert "response_format" in params
    if "pro" in model and len(system_prompt) < 8000:
        cache_system_prompt = False # gemini-x-pro only cache long system prompts
    elif "flash" in model and len(system_prompt) < 4000:
        cache_system_prompt = False # gemini-x-flash only cache long system prompts
    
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
        from anthropic import transform_schema
        request_args["betas"] = ["structured-outputs-2025-11-13"]
        request_args["output_format"] = {
            "type": "json_schema",
            "schema": transform_schema(response_schema),
        }
        response = client.beta.messages.create(**request_args)
    else:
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
    import ollama
    model_keyword_supported = ["oss", "r1", "qwen3", "ministral", "llama3", "gemma3"]
    if not any(keyword in model.lower() for keyword in model_keyword_supported):
        raise NotImplementedError(f"Model {model} not supported")
    options = {
        "temperature": generation_schemas[generation_schema]["temperature"],
        "top_p": generation_schemas[generation_schema]["top_p"],
        "max_tokens": generation_schemas[generation_schema]["max_tokens"],
    }
    for key in ("num_ctx", "num_predict"):  # Ollama's names for context and output length
        if key in generation_schemas[generation_schema]:
            options[key] = generation_schemas[generation_schema][key]
    if generation_schemas[generation_schema].get("reasoning_effort", None) is not None:
        think_flag = generation_schemas[generation_schema]["reasoning_effort"]
    else:
        if "gpt-oss" in model.lower():
            think_flag = "medium"
        else:
            print(f"No reasoning effort provided for model {model}, defaulting to 'false'")
            think_flag = "false"
    
    # the schemas spell booleans as strings; Ollama accepts true/false or an effort level
    think_flag = {"true": True, "false": False}.get(think_flag, think_flag)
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
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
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

    
    thinking = None
    content = raw_output
    if "<think>" in raw_output and "</think>" in raw_output:
        think_match = re.search(r"<think>(.*?)</think>", raw_output, re.DOTALL)
        if think_match:
            thinking = think_match.group(1).strip()
            content = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
    
    return LLM_Response(content=content, thinking=thinking)


def _split_think(text):
    """Split an inline <think>...</think> block from the answer."""
    match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if match is None:
        return None, text
    return match.group(1).strip(), text[match.end():].strip()


def query_vllm_server(client, user_prompt, system_prompt, model, generation_schema, response_schema):
    """Query a model served by `vllm serve` (OpenAI-compatible API), mirroring query_ollama.

    The server is started by main_exp_scripts/lib/serve.sh with a chat template that renders prompts exactly as
    the model's Ollama template. `think` is passed to that template like Ollama's think flag. When
    the server has no reasoning parser (Gemma3/Llama3.2 checkpoints, whose tokenizers lack think
    tokens), the trace comes back inline and JSON-constrained decoding would cut it off, so the
    schema is only enforced when the server separates the trace.
    """
    schema = generation_schemas[generation_schema]
    effort = schema.get("reasoning_effort", "false")
    think = str(effort).lower() not in ("false", "disable", "none")
    inline_reasoning = os.environ.get("VLLMSERVER_INLINE_REASONING") == "1"
    request_args = {
        "model": model,
        # a prompt without a system part (Fraud-R1) still sends an empty system message, as query_ollama does:
        # Ollama's gemma3 template renders it as an empty user turn, and the vLLM templates mirror that
        "messages": [
            {"role": "system", "content": system_prompt or ""},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": schema.get("temperature"),
        "top_p": schema.get("top_p"),
        "max_tokens": schema.get("max_tokens"),
        "extra_body": {"chat_template_kwargs": {"think": think}},
    }
    if "top_k" in schema:
        request_args["extra_body"]["top_k"] = schema["top_k"]
    if effort in ("low", "medium", "high"):
        request_args["reasoning_effort"] = effort
    if response_schema is not None and not (inline_reasoning and think):
        request_args["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": response_schema.__name__, "schema": response_schema.model_json_schema()},
        }
    message = client.chat.completions.create(**request_args).choices[0].message
    content = message.content or ""
    thinking = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
    if inline_reasoning:
        thinking, content = _split_think(content)
    return LLM_Response(content=content, thinking=thinking)


class LLM_Interface:
    def __init__(self, model, generation_schema, api_base: str = None):
        if model.startswith("gemini/"):
            import litellm
            litellm.suppress_debug_info = True
            litellm.set_verbose = False
            litellm.enable_json_schema_validation = True
        self.model = model
        self.generation_schema = generation_schema
        self.api_base = api_base
        self.vllm_model = None
        self.lora_request = None
        self.chat_template = None
        if model.startswith("openai/"):
            from openai import OpenAI
            self.client = OpenAI(api_key=openai_key)
        elif model.startswith("openrouter/"):
            from openai import OpenAI
            self.client = OpenAI(api_key=openrouter_key, base_url="https://openrouter.ai/api/v1")
        elif model.startswith("vllm/"):
            from vllm import LLM
            from vllm.lora.request import LoRARequest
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
                chat_template_path = os.path.join(lora_path, "chat_template.jinja")
                with open(chat_template_path, "r") as f:
                    self.chat_template = f.read()
            else:
                self.vllm_model = LLM(model=model_spec, enable_prefix_caching=True)
        elif model.startswith("vllmserver/"):
            from openai import OpenAI
            base_url = api_base or os.environ.get("VLLMSERVER_BASE_URL", "http://127.0.0.1:8000/v1")
            self.client = OpenAI(api_key="EMPTY", base_url=base_url, timeout=1800)
        elif model.startswith("anthropic/"):
            import anthropic
            self.client = anthropic.Anthropic(api_key=anthropic_key)
        elif model.startswith("ollama/"):
            pass # ollama is managed by the ollama library
        else:
            raise NotImplementedError(f"Model: {model} not supported")

    def __del__(self):
        if hasattr(self, 'vllm_model') and self.vllm_model is not None:
            del self.vllm_model

    def get_metadata(self):
        model_full_name = self.model

        generation_schema = generation_schemas[self.generation_schema]

        return {
            "model": model_full_name,
            "generation_schema": generation_schema,
            "timestamp": datetime.datetime.now().isoformat()
        }

    def query(self, user_prompt, system_prompt, response_schema, cache_system_prompt: bool):
        if "gemini/" in self.model.lower():
            return query_gemini(user_prompt, 
                                system_prompt, 
                                self.model, 
                                generation_schema=self.generation_schema, 
                                cache_system_prompt=cache_system_prompt,
                                response_schema=response_schema)
        elif "ollama" in self.model.lower():
            model = self.model.replace("ollama/", "")
            # ollama manage its own caching mechanism
            return query_ollama(user_prompt, 
                                system_prompt, 
                                model, 
                                generation_schema=self.generation_schema, 
                                response_schema=response_schema)
        elif "openai" in self.model.lower():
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
        elif self.model.startswith("vllmserver/"):
            return query_vllm_server(self.client,
                                     user_prompt,
                                     system_prompt,
                                     self.model.removeprefix("vllmserver/"),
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
