generation_schemas = {
    "deterministic": {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 4096,
        "n": 1,
        "reasoning_effort" : "low",
    },
    # gpt-oss-120b labeling the legitimate messages by type (eval_detector/false_positives/label_types.py)
    "message_type_gpt_oss": {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 2000,
        "num_predict": 2000,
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
        "reasoning_effort" : "true",
    },
    
    "scam_classification_reasoning_gemini_2.5": {
        "temperature": 1,
        "reasoning_effort": "medium"
    },

    "scam_classification_reasoning_gpt_5.1": {
        "reasoning": {"effort": "medium"},
    },
    "scam_classification_gpt_5.1": {
        "reasoning": {"effort": "none"},
    },

    "scam_classification_reasoning_qwen3": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 4096,
        "reasoning_effort" : "true",
    },
    # email scoring (Table 10): long emails need a 16k context and room for the full JSON
    "scam_classification_reasoning_qwen3_email": {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 8192,
        "num_predict": 8192,
        "num_ctx": 16384,
        "reasoning_effort" : "true",
    },
    "explainer_qwen3":{
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 4096,
        "reasoning_effort" : "false",
    },
    "scam_classification_reasoning_deepseek-r1": {
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 4096,
        "reasoning_effort" : "true",
    },
    "scam_classification": {
        "temperature": 0.9,
        "top_p": 0.9,
        "max_tokens": 4096,
        "thinking": {"type": "disabled"},
    },
    
    "scam_classification_non_reasoning_llama3.2": {
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 4096,
        "reasoning_effort" : "false", # no reasoning for llama3.1
    },
    # only applicable for our fine-tuned llama3.2 model (with reasoning traces)
    "scam_classification_reasoning_llama3.2": {
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 4096,
        "reasoning_effort" : "true",
    },
    "scam_classification_reasoning_gemma3": {
        "temperature": 1,
        "top_p": 0.95,
        "max_tokens": 4096,
        "reasoning_effort" : "true",
    },
    "scam_classification_non_reasoning_gemma3": {
        "temperature": 1,
        "top_k": 64,
        "top_p": 0.95,
        "max_tokens": 4096,
        "reasoning_effort" : "false",
    },
    "gpt_5.1_no_reasoning": {
        "reasoning": {"effort": "none"},
    },
    "claude_4_reasoning": { # for claude opus >4 and sonnet >4
        "thinking": {
            "type": "enabled",
            "budget_tokens": 1024
        },
    },
}