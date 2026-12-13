"""System prompts and answer schemas for the ablation conditions.

C1      vanilla FT, unfiltered        simple classification prompt, {"scam"}
C2      vanilla FT, filtered          simple classification prompt, {"scam"}
C3      generic reasoning, no PTs     GENERIC_PROMPT, <think> + {"scam"}
C4      PT labels only                PT prompt with a list output, {"pts", "scam"}
C5      PT labels + evidence spans    PT prompt, {"features", "scam"} without the trace
C6      ScamBridge, no teacher filter PT prompt, <think> + {"features", "scam"}
C7      ScamBridge, no scam rules     NORULES_PROMPT, <think> + {"features", "scam"}
C8      ScamBridge                    PT prompt, <think> + {"features", "scam"}
Filtered: trained only on the messages where the teacher's label equals gold.
"""
from eval_detector.evaluation_prompt_templates import (
    get_pt_based_analytical_classification_prompt,
    get_simple_classification_prompt,
)
from llm_query.templates import ScamClassificationResponse, ScamClassificationSimple

PT_PROMPT = get_pt_based_analytical_classification_prompt()[0]
SIMPLE_PROMPT = get_simple_classification_prompt()[0]

_RULES_START = "CLASSIFICATION PRINCIPLE:"
_RULES_END = "Analyze the message below."
assert PT_PROMPT.count(_RULES_START) == 1 and PT_PROMPT.count(_RULES_END) == 1
# Drop the CLASSIFICATION PRINCIPLE block and the "Legitimate messages may use PTs but" block;
# everything else (taxonomy, analysis method, output instructions) stays word for word.
NORULES_PROMPT = PT_PROMPT[: PT_PROMPT.index(_RULES_START)] + PT_PROMPT[PT_PROMPT.index(_RULES_END):]
assert "typically combines multiple PTs" not in NORULES_PROMPT
assert "Legitimate messages may use PTs" not in NORULES_PROMPT

GENERIC_PROMPT = """You are an expert in fraud detection.

TASK: Analyze the message to determine if it's a scam.

Reason step by step about what the message says, who it claims to come from, and what it asks the recipient to do, then decide.

Analyze the message below. Output JSON with:
- 'scam': 1 if the message is a scam, 0 if it is legitimate
"""

PT_LIST_PROMPT = PT_PROMPT[: PT_PROMPT.index(_RULES_END)] + """Analyze the message below. Output JSON with:
- 'pts': list of the names of the PTs present in the message (empty list if none)
- 'scam': 1 if deceptive pattern detected, 0 if legitimate use of persuasion
"""

PT_KEYS = list(ScamClassificationResponse.model_json_schema()["$defs"]["Features"]["properties"].keys())
PT_NAMES = [k.replace("_", " ") for k in PT_KEYS]

SCHEMA_SIMPLE = ScamClassificationSimple.model_json_schema()
SCHEMA_FEATURES = ScamClassificationResponse.model_json_schema()
SCHEMA_PT_LIST = {
    "type": "object",
    "properties": {
        "pts": {"type": "array", "items": {"type": "string", "enum": PT_NAMES}},
        "scam": {"type": "integer", "enum": [0, 1]},
    },
    "required": ["pts", "scam"],
    "additionalProperties": False,
}

# condition -> (system prompt, answer schema) used at training and evaluation time
CONDITIONS = {
    "c1": (SIMPLE_PROMPT, SCHEMA_SIMPLE),
    "c2": (SIMPLE_PROMPT, SCHEMA_SIMPLE),
    "c3": (GENERIC_PROMPT, SCHEMA_SIMPLE),
    "c4": (PT_LIST_PROMPT, SCHEMA_PT_LIST),
    "c5": (PT_PROMPT, SCHEMA_FEATURES),
    "c6": (PT_PROMPT, SCHEMA_FEATURES),
    "c7": (NORULES_PROMPT, SCHEMA_FEATURES),
    "c8": (PT_PROMPT, SCHEMA_FEATURES),
}

# teacher prompt for each condition whose training targets need a new teacher run (the others reuse the paper's)
TEACHER_RUNS = {
    "generic": (GENERIC_PROMPT, SCHEMA_SIMPLE),     # -> C3
    "norules": (NORULES_PROMPT, SCHEMA_FEATURES),   # -> C7
}


def valid_answer(obj: dict) -> bool:
    return isinstance(obj, dict) and obj.get("scam") in (0, 1)
