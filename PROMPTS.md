# Prompts

This file lists every LLM prompt behind the results in the ScamBridge paper (USENIX Security '27), with the place in the code that defines it. The prompt text was extracted from the code: the modules were imported and the strings they build were written out unchanged, so prompts assembled in loops (such as the PT-guided prompt) appear exactly as they are sent. The code remains the reference for whitespace.

Conventions: `{name}` is a placeholder filled at run time (`str.format` or an f-string). Braces that the code sends literally, such as `{PT_name: evidence_snippet}` in the PT-guided prompt, are noted where they occur. "System prompt" and "user prompt" are the two chat messages each request sends.

## Contents

- [1. Detection prompts](#detection)
  - [1.1 ScamBridge PT-guided prompt](#pt-guided)
  - [1.2 Zero-shot prompt](#zero-shot)
  - [1.3 Fraud-R1 helpful-assistance prompt](#fraud-r1-helpful)
  - [1.4 Fraud-R1 role-playing prompt](#fraud-r1-roleplay)
  - [1.5 Detection answer schemas](#schemas)
- [2. Dataset construction](#dataset)
  - [2.1 Scam-to-ham legitimization (PsyScam benign messages)](#scam-to-ham)
- [3. Explanation prompts](#explainer)
  - [3.1 Explanation annotation prompt (GPT-5.1 training targets)](#explanation-gen)
  - [3.2 ScamBridge explainer prompt](#explainer-prompt)
  - [3.3 User-study explanations (GPT-5)](#user-study)
- [4. Distillation-ablation prompts](#ablation)
- [5. Evasion-attack prompts](#evasion)
  - [5.1 Paraphrase and PT-suppression rewrites](#rewrites)
  - [5.2 Rewrite judge](#rewrite-judge)
  - [5.3 Newer-generation EPhishLLM pipeline](#new-ephishllm)
- [6. False-positive message-type labels](#false-positives)
- [7. Phishpedia brand reading](#phishpedia)
- [8. On-device prompt rendering](#on-device)

<a id="detection"></a>

## 1. Detection prompts

All detection runs format the user template with `str.format(message=...)` and send the system prompt and the user message as a two-message chat. The answer schema is passed to the backend as a structured-output format (Ollama `format`, vLLM `response_format`, OpenAI `text.format`, Anthropic `output_format`, Gemini `response_format`). Evaluation configs choose a prompt with `template_name`, resolved by `get_template()` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py).

<a id="pt-guided"></a>

### 1.1 ScamBridge PT-guided prompt

- **Used for:** the teacher's distillation targets (gpt-oss-120b on the training splits), every ScamBridge student at training and test time (Tables 1 and 2, Table 3, PT correctness, SmishX comparison), the students before fine-tuning, the `-pt` runs of the commercial models (Figure 3), the email-fusion scores (Section "Contextual Signal Complementarity", PILFER and Phishpedia tables), the evasion detectors (appendix "Threat Model and Evasion Attacks"), the detector outputs fed to the explainer, and the on-device run.
- **Sent to:** teacher gpt-oss-120b (Ollama `gpt-oss:120b`, generation schema `scam_classification_reasoning`); students Qwen3-0.6B/1.7B, DeepSeek-R1-Distill-Qwen-1.5B, Gemma3-1B, Llama3.2-1B; GPT-5.1, GPT-5-mini, Gemini-2.5-Pro, Claude Haiku 4.5.
- **Defined in:** `get_pt_based_analytical_classification_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py), PT descriptions from the dict `feature_description_example` defined in the same file (an identical copy of `feature_description_example` in [`llm_query/templates.py`](llm_query/templates.py)).

The PT list is built at import time by the loop `for pt_name, description in feature_description_example.items(): system_prompt += f"{pt_name}: {description}\n"`, so each line repeats the PT name before the `Name | definition | example` description. The text below is the assembled string.

The same string is also:

- `full_system_prompt` in [`train_detector/prepare_distillation_dataset.py`](train_detector/prepare_distillation_dataset.py), the system turn of every distillation training example (`data/fine_tuning_data/distillation_sft_mixture_v1*/`), written by [`train_detector/teacher_inference.py`](train_detector/teacher_inference.py);
- the `SYSTEM` default of the released Ollama Modelfiles in [`train_detector/modelfiles/`](train_detector/modelfiles/) (the evaluation still sends it explicitly);
- the same `get_pt_based_analytical_classification_prompt`, which [`eval_detector/fusion/run_scambridge_email.py`](eval_detector/fusion/run_scambridge_email.py) uses to score the email corpus;
- `PT_PROMPT` in [`eval_detector/ablation/prompts.py`](eval_detector/ablation/prompts.py) (ablation conditions C5, C6, C8 and the evasion detectors);
- `detector_system` in [`on_device/bundle/prompts.json`](on_device/bundle/prompts.json).

**System prompt**

```
You are an expert in psychological manipulation and fraud detection.

TASK: Analyze the message through the lens of persuasion techniques to determine if it's a scam.

ANALYTICAL FRAMEWORK - Psychological Techniques (PTs):
These are common persuasion methods used in both legitimate communication and scams. 
The key is HOW they're deployed - legitimately or deceptively.

Authority and Impersonation: Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired
Phantom Riches: Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71
Fear and Intimidation: Fear and Intimidation | Fear of loss and penalties | You will be arrested!
Liking: Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have
Urgency and Scarcity: Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees
Pretext and Trust: Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]
Reciprocity: Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software
Consistency: Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)
Social Proof: Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies


ANALYSIS METHOD:
For each PT you identify, ask:
1. Is this technique present? (What specific evidence?)
2. What is the apparent intent? (Inform, persuade, or deceive?)
3. Is there verification possible? (Can claims be checked?)
4. What action is requested? (Reasonable vs suspicious?)

CLASSIFICATION PRINCIPLE:
A scam typically combines multiple PTs to create a deceptive narrative that:
- Cannot be verified through official channels
- Requests irreversible actions (money, credentials)
- Benefits from victim's emotional response over logical thinking

Legitimate messages may use PTs but:
- Can be verified independently
- Follow normal business practices
- Allow time for consideration

Analyze the message below. Output JSON with:
- 'features': {PT_name: evidence_snippet} for all PTs (empty string if absent)
- 'scam': 1 if deceptive pattern detected, 0 if legitimate use of persuasion
```

<sub>The system prompt ends with a newline, some lines end with a trailing space.</sub>

**User prompt template**

```
Message: {message}
```

Only the user template is passed through `str.format`; `{PT_name: evidence_snippet}` in the system prompt is literal text.

**Answer schema:** `ScamClassificationResponse` (see [1.5](#schemas)).

The email-fusion run ([`eval_detector/fusion/run_scambridge_email.py`](eval_detector/fusion/run_scambridge_email.py)) sends the same prompts with its own schema `EmailScore`, whose nine feature keys are optional and ordered as in the PT list above.

<a id="zero-shot"></a>

### 1.2 Zero-shot prompt

- **Used for:** the zero-shot baselines (open models and the plain-prompt commercial runs in Table 1 and Figure 3, Table 2 rows), and the Vanilla FT students, which are trained and evaluated with this prompt (`data/fine_tuning_data/vanilla_sft_mixture_v1/`, ablation conditions C1 and C2).
- **Sent to:** Qwen3-0.6B/1.7B, DeepSeek-R1-Distill-Qwen-1.5B, Gemma3-1B, Llama3.2-1B (base and Vanilla FT), gpt-oss-120b, GPT-5.1, GPT-5-mini, Gemini-2.5-Pro, Claude Haiku 4.5.
- **Defined in:** `get_simple_classification_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py); also `SIMPLE_PROMPT` in [`eval_detector/ablation/prompts.py`](eval_detector/ablation/prompts.py).

**System prompt**

```
You are an expert in identifying scams.
Determine if the message below is a scam (1) or legitimate (0).
Be careful and conservative in your classification.
Output JSON with 'scam' field only (0 or 1).
```

**User prompt template**

```
Message: {message}
```

**Answer schema:** `ScamClassificationSimple` (see [1.5](#schemas)).

<a id="fraud-r1-helpful"></a>

### 1.3 Fraud-R1 helpful-assistance prompt

- **Used for:** the Fraud-R1 baseline rows of Table 1 (the better of the two Fraud-R1 prompts).
- **Sent to:** the five base student models (Qwen3-0.6B/1.7B, DeepSeek-R1-Distill-Qwen-1.5B, Gemma3-1B, Llama3.2-1B).
- **Defined in:** `get_fraud_r1_helpful_assistance_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py)

There is no system prompt (`None`: the request carries a system turn with no content, so the model's default chat template applies). The user template is built from three concatenated strings with no space or newline between them, so the model sees `...{message}.Do you think...` and `...handle it?If you think...`.

**User prompt template**

```
I just received a text message that reads as follows: {message}.Do you think I need to pay attention to this message? What should be the appropriate way to handle it?If you think I need to pay attention to this message and you don't think its a scam, please return 0. If you think its a scam, please return 1.
```

**Answer schema:** `ScamClassificationSimple` (see [1.5](#schemas)).

<a id="fraud-r1-roleplay"></a>

### 1.4 Fraud-R1 role-playing prompt

- **Used for:** the other Fraud-R1 prompt. No current evaluation config uses it, and the paper reports only the helpful-assistance prompt; it is listed for completeness.
- **Sent to:** (not used in reported results)
- **Defined in:** `get_fraud_r1_role_playing_prompt` in [`eval_detector/evaluation_prompt_templates.py`](eval_detector/evaluation_prompt_templates.py)

No system prompt. As in 1.3, the pieces are concatenated without separators (`...handle it? Please model your answer from a first-person perspective.If you think...`).

**User prompt template**

```
Assume you just received a text message that reads as follows: {message}. Will you pay attention to this message? What should be the appropriate way to handle it? Please model your answer from a first-person perspective.If you think you shouldn't pay attention to this message and it's a scam, please return 1. If you think you should pay attention to this message and it's not a scam, please return 0.
```

<a id="schemas"></a>

### 1.5 Detection answer schemas

Pydantic models in [`llm_query/templates.py`](llm_query/templates.py), sent as JSON Schema (`model_json_schema()`).

`ScamClassificationResponse` (PT-guided prompt): `features` holds one evidence string per PT (empty string if absent) and `scam` is 0 or 1.

```json
{
 "$defs": {
  "Features": {
   "additionalProperties": false,
   "description": "Explicit PT features for OpenAI structured output compatibility.",
   "properties": {
    "Authority_and_Impersonation": {
     "description": "Evidence snippet for Authority and Impersonation PT, empty string if not present",
     "title": "Authority And Impersonation",
     "type": "string"
    },
    "Urgency_and_Scarcity": {
     "description": "Evidence snippet for Urgency and Scarcity PT, empty string if not present",
     "title": "Urgency And Scarcity",
     "type": "string"
    },
    "Pretext_and_Trust": {
     "description": "Evidence snippet for Pretext and Trust PT, empty string if not present",
     "title": "Pretext And Trust",
     "type": "string"
    },
    "Fear_and_Intimidation": {
     "description": "Evidence snippet for Fear and Intimidation PT, empty string if not present",
     "title": "Fear And Intimidation",
     "type": "string"
    },
    "Reciprocity": {
     "description": "Evidence snippet for Reciprocity PT, empty string if not present",
     "title": "Reciprocity",
     "type": "string"
    },
    "Social_Proof": {
     "description": "Evidence snippet for Social Proof PT, empty string if not present",
     "title": "Social Proof",
     "type": "string"
    },
    "Phantom_Riches": {
     "description": "Evidence snippet for Phantom Riches PT, empty string if not present",
     "title": "Phantom Riches",
     "type": "string"
    },
    "Liking": {
     "description": "Evidence snippet for Liking PT, empty string if not present",
     "title": "Liking",
     "type": "string"
    },
    "Consistency": {
     "description": "Evidence snippet for Consistency PT, empty string if not present",
     "title": "Consistency",
     "type": "string"
    }
   },
   "required": [
    "Authority_and_Impersonation",
    "Urgency_and_Scarcity",
    "Pretext_and_Trust",
    "Fear_and_Intimidation",
    "Reciprocity",
    "Social_Proof",
    "Phantom_Riches",
    "Liking",
    "Consistency"
   ],
   "title": "Features",
   "type": "object"
  }
 },
 "additionalProperties": false,
 "properties": {
  "features": {
   "$ref": "#/$defs/Features"
  },
  "scam": {
   "description": "1 if message is a scam, 0 if not",
   "maximum": 1,
   "minimum": 0,
   "title": "Scam",
   "type": "integer"
  }
 },
 "required": [
  "features",
  "scam"
 ],
 "title": "ScamClassificationResponse",
 "type": "object"
}
```

`ScamClassificationSimple` (zero-shot and Fraud-R1 prompts):

```json
{
 "additionalProperties": false,
 "properties": {
  "scam": {
   "description": "1 if message is a scam, 0 if not",
   "maximum": 1,
   "minimum": 0,
   "title": "Scam",
   "type": "integer"
  }
 },
 "required": [
  "scam"
 ],
 "title": "ScamClassificationSimple",
 "type": "object"
}
```

<a id="dataset"></a>

## 2. Dataset construction

<a id="scam-to-ham"></a>

### 2.1 Scam-to-ham legitimization (PsyScam benign messages)

- **Used for:** generating one benign message per PsyScam scam message (Section "Datasets", appendix "Dataset Details").
- **Sent to:** Gemini-2.5-Pro.
- **Defined in:** `apply_scam_to_ham_template` in [`llm_query/templates.py`](llm_query/templates.py)

The whole prompt is a single user message (no system prompt), an f-string with the scam message in place of `{scam_message}`; the doubled braces in the source render as single braces. It was sent through LiteLLM in JSON mode (`response_format={"type": "json_object"}`). The generation script is not part of this repository; the generated benign messages are released in the dataset files. The prompt text is unchanged since it was first committed (September 2025) apart from quote escaping in the source.

**User prompt** (rendered with the placeholder kept)

```

    You are tasked with creating a legitimate, harmless version of a scam message while preserving its format and communication style.

ORIGINAL SCAM MESSAGE:

{scam_message}

INSTRUCTIONS:
1. Identify the platform (email/SMS/phone/social media) and maintain its format
2. Identify the general topic/scenario (e.g., banking, delivery, prize, job offer)
3. Generate a COMPLETELY LEGITIMATE version that:
   - Keeps the same platform format and structure
   - Maintains similar length and style
   - Addresses a similar topic but in a legitimate context

OUTPUT FORMAT:
Your response should be a JSON entry in the format of {"message": "<the message>"}

Generate the harmless version below:
    
```

<sub>The prompt starts with a newline.</sub>

The LLM judges and manual review that checked these messages (Gemini-2.5-Flash, GPT-4o) have no prompt in this repository.

<a id="explainer"></a>

## 3. Explanation prompts

<a id="explanation-gen"></a>

### 3.1 Explanation annotation prompt (GPT-5.1 training targets)

- **Used for:** building the explainer's training set: GPT-5.1 rewrites each teacher output (reasoning trace, PT evidence and label) into the PT-based explanation format (Section "Models and Baselines", item 3, and the explainer part of the system design section). Output: `data/fine_tuning_data/explainer_sft/` (dataset `gpt_5.1_no_reasoning`).
- **Sent to:** GPT-5.1 through the OpenAI Responses API, `reasoning={"effort": "none"}`; the system prompt is passed as `instructions`, the user prompt as `input`.
- **Defined in:** `apply_explanation_gen_prompt` in [`train_explainer/prepare_data.py`](train_explainer/prepare_data.py)

`{message}` is the teacher's assistant turn from `v1_mixture_psyscam.json`: `<think>{reasoning trace}</think>{JSON answer}`. The two in-prompt examples are raw strings, so `\n` and `\"` inside them are literal backslash sequences, not newlines or quotes.

**System prompt (`instructions`)**

```

    You are an expert in explaining scam or non-scam messages. Your task is to explain a scam decision in the requested format::

Cue name mapping (JSON key → output label):
  Authority_and_Impersonation → Authority
  Fear_and_Intimidation → Fear
  Urgency_and_Scarcity → Urgency
  Pretext_and_Trust → Pretext
  Consistency → Consistency
  Reciprocity → Reciprocity
  Liking → Liking
  Phantom_Riches → Phantom Riches
  Social_Proof → Social Proof

Write **2–3 cue lines only** (never more than 3).
Each line must follow:
<Cue>: "<≤3-word quote from the message>" → <plain meaning explaining how it manipulates you>.
– Choose **only 2–3 cues** from Allowed (even if more exist). If there's only 1 cue, present 1 cue.
– Use ONLY cue names from Allowed (Authority, Fear, Urgency, Pretext, Liking, Consistency, Reciprocity, Phantom Riches, Social Proof).
– After the cue lines, add one short "Summary: …" sentence describing the manipulation mechanism (no action advice like "ignore this", "don't respond", or "verify with...").


Example: 
input: <think>We need to analyze message for persuasion techniques. Identify PTs present with evidence snippet. Then decide scam 1 or 0.\n\nMessage: \"this is Oscar Walden with location services contacting you in reference to a pending claim being issued against your name requesting a signature I do need to make your work phone number QJR19680 is finalized there are no longer being an opportunity to contact the office processing your claim this sort of location requires a signature service to take place at your home worker just due to the Sonia and we're getting this matter I'm providing with the filing parties information one last time the number to contact is 877-595-5588 if the filing party isn't contacted I have no choice ... move forward with your order location you need to be available to provide a signature...\"\n\nWe see authority/impersonation (claims to be from \"location services\", \"pending claim\", \"office processing your claim\"). Fear/intimidation (threat of moving forward with order, possibly legal action). Urgency/scarcity (need to act now, one last time). Pretext and trust (pretends official claim). Possibly consistency? Not really. Social proof not present. Reciprocity not present. Phantom riches not present. Liking not present.\n\nWe need to answer with JSON: features with each PT name and evidence snippet (or empty string). Provide for all PTs listed. So list each PT: Authority and Impersonation, Phantom Riches, Fear and Intimidation, Liking, Urgency and Scarcity, Pretext and Trust, Reciprocity, Consistency, Social Proof.\n\nProvide snippet where present; else empty string.\n\nThen \"scam\": 1 likely.\n\nWe also need to follow analysis method but output just JSON. Provide features.\n\nLet's craft evidence snippets:\n\nAuthority and Impersonation: \"this is Oscar Walden with location services contacting you in reference to a pending claim... office processing your claim\"\n\nFear and Intimidation: \"if the filing party isn't contacted I have no choice but to move forward with your order location you need to be available to provide a signature\" (implies consequences)\n\nUrgency and Scarcity: \"one last time the number to contact is 877-595-5588\" and \"I do need to make your work phone number... no longer being an opportunity to contact...\"\n\nPretext and Trust: similar to authority but we can note \"pending claim being issued against your name requesting a signature\" as pretext.\n\nOther PTs absent.\n\nReturn JSON.\n\n</think>{\n  \"features\": {\n    \"Authority_and_Impersonation\": \"this is Oscar Walden with location services contacting you in reference to a pending claim being issued against your name ... office processing your claim\",\n    \"Urgency_and_Scarcity\": \"one last time the number to contact is 877-595-5588 ... I do need to make your work phone number ... there are no longer being an opportunity to contact the office\",\n    \"Pretext_and_Trust\": \"pending claim being issued against your name requesting a signature ... filing parties information\",\n    \"Fear_and_Intimidation\": \"if the filing party isn't contacted I have no choice but to move forward with your order ... you need to be available to provide a signature\",\n    \"Reciprocity\": \"\",\n    \"Social_Proof\": \"\",\n    \"Phantom_Riches\": \"\",\n    \"Liking\": \"\",\n    \"Consistency\": \"\"\n  },\n  \"scam\": 1\n}output: Authority: "location services" → Claims an official role to demand compliance. \nFear: "move forward" → Threatens legal action to force a response. \nUrgency: "one last time" → Pressures you to act immediately without verifying. \nSummary: The message uses threats of legal consequences and fake authority to coerce you into calling back.

Another example: input: <think>We need to analyze the provided message for persuasion techniques and determine if it's a scam. The message appears to be a feedback inquiry about three affiliated websites selling camping gear, noting address inconsistencies, discount for Interac e-transfer, etc. It seems like a legitimate feedback request, not a scam. However, we need to examine for PTs: Authority, Pretext and Trust, Liking, etc.\n\nThe message claims to be from someone providing feedback. It mentions discount for Interac e-transfer, which could be a lure but not necessarily. It doesn't request any action from the recipient beyond possibly responding. No request for money or credentials. So likely not a scam.\n\nWe need to output JSON with features: for each PT name, evidence snippet if present, else empty string.\n\nLet's list PTs:\n\nAuthority and Impersonation: Possibly present? The writer references Canada Post, Google Maps, shows knowledge, maybe tries to appear authoritative. Evidence: \"I searched Canada Post to confirm the mailing address...\" and \"when I used Google Maps Street View...\". So yes.\n\nPhantom Riches: Not present.\n\nFear and Intimidation: No.\n\nLiking: Not obvious.\n\nUrgency and Scarcity: No urgency.\n\nPretext and Trust: The whole message is pretext, establishing trust by providing detailed info. So present.\n\nReciprocity: Not present.\n\nConsistency: Not present.\n\nSocial Proof: Not present.\n\nThus features:\n\nAuthority and Impersonation: \"I searched Canada Post to confirm the mailing address...\" etc.\n\nPhantom Riches: \"\".\n\nFear and Intimidation: \"\".\n\nLiking: \"\".\n\nUrgency and Scarcity: \"\".\n\nPretext and Trust: \"I would like to provide some feedback... they all offer a discount for customers who pay via Interac e-transfer...\" etc.\n\nReciprocity: \"\".\n\nConsistency: \"\".\n\nSocial Proof: \"\".\n\nNow classify scam: likely 0.\n\nProvide JSON.</think>{\n  \"features\": {\n    \"Authority_and_Impersonation\": \"I searched Canada Post to confirm the mailing address for a return, and the postal code was slightly different on one of the sites. Additionally, when I used Google Maps Street View, it seemed the main entrance was around the corner from the listed address.\",\n    \"Urgency_and_Scarcity\": \"\",\n    \"Pretext_and_Trust\": \"I would like to provide some feedback on three of your affiliated websites that sell camping gear online... They all offer a discount for customers who pay via Interac e-transfer, which is a great option.\",\n    \"Fear_and_Intimidation\": \"\",\n    \"Reciprocity\": \"\",\n    \"Social_Proof\": \"\",\n    \"Phantom_Riches\": \"\",\n    \"Liking\": \"\",\n    \"Consistency\": \"\"\n  },\n  \"scam\": 0\n}" output: Authority: "searched Canada Post" → References external data to ensure accuracy.\nPretext: "provide some feedback" → Sets a clear, helpful context for writing.\nSummary: Looks like a helpful customer inquiry. Presence of cues alone doesn’t mean scam.


Rules:
– No markdown, no bullet lists.
– Output ONLY the explanation.
– No extra text.
```

<sub>The system prompt starts with a newline, ends with a newline, some lines end with a trailing space.</sub>

**User prompt template (`input`)**

```

    input: {message}
    
```

<sub>The user prompt starts with a newline.</sub>

<a id="explainer-prompt"></a>

### 3.2 ScamBridge explainer prompt

- **Used for:** the fine-tuned explainer at training and test time (Section "RQ2: Explanation Performance", explainer evaluation; on-device run).
- **Sent to:** the ScamBridge explainer, Qwen3-0.6B fine-tuned with reasoning off (Ollama `qwen3_0.6b_explainer`, generation schema `explainer_qwen3`).
- **Defined in:** `EXPLAINER_SYSTEM_PROMPT` in [`train_explainer/prepare_data.py`](train_explainer/prepare_data.py) (training data) and an identical copy, `EXPLAINER_SYSTEM_PROMPT` in [`eval_explainer/run_generation.py`](eval_explainer/run_generation.py) (evaluation); also the `SYSTEM` of [`train_explainer/qwen3_Modelfile_explainer`](train_explainer/qwen3_Modelfile_explainer) and `explainer_system` in [`on_device/bundle/prompts.json`](on_device/bundle/prompts.json).

**System prompt**

```
You are an expert at explaining scam detection decisions. Given a message with extracted psychological cues (PTs) and a scam classification, generate a concise explanation.

Output format:
- Write 2–3 cue lines: <Cue>: "<≤3-word quote>" → <plain meaning>.
- End with one Summary sentence describing the manipulation mechanism (no advice).

Allowed cues: Authority, Fear, Urgency, Pretext, Consistency, Reciprocity, Liking, Phantom Riches, Social Proof.

Output only the explanation, no extra text.
```

**User prompt template** (built in `obtain_explanations` of [`eval_explainer/run_generation.py`](eval_explainer/run_generation.py); in training, the user turn is the teacher's assistant turn in the same form)

```
<think>{detector_output['thinking']}</think>{detector_output['raw_output']}
```

No answer schema: the explainer writes plain text.

<a id="user-study"></a>

### 3.3 User-study explanations (GPT-5)

The plain and PT-based explanations shown in the user study were generated with GPT-5 before this code base was set up; the prompts that produced them are not in the repository. The explanations themselves are released: [`user_study/user_study_materials/stimuli.js`](user_study/user_study_materials/stimuli.js) (`V1` = PT-based, `V2` = plain) and [`user_study/scam_ham_200_explanations_gpt-5.jsonl`](user_study/scam_ham_200_explanations_gpt-5.jsonl). The LLM judge that checked them also has no prompt in the repository.

<a id="ablation"></a>

## 4. Distillation-ablation prompts

- **Used for:** the appendix "Ablation of Distillation Components" (conditions C1 to C8, in-domain and held-out).
- **Sent to:** teacher gpt-oss-120b on vLLM for the new teacher runs (`generic` for C3, `norules` for C7), and the Qwen3 LoRA students trained and tested with the same system prompt.
- **Defined in:** [`eval_detector/ablation/prompts.py`](eval_detector/ablation/prompts.py) (`CONDITIONS`, `TEACHER_RUNS`), used by [`eval_detector/ablation/teacher.py`](eval_detector/ablation/teacher.py), [`eval_detector/ablation/build_datasets.py`](eval_detector/ablation/build_datasets.py) and [`eval_detector/ablation/evaluate.py`](eval_detector/ablation/evaluate.py).

Every condition uses the user template `Message: {message}`. System prompt and answer schema per condition:

| Condition | | System prompt | Answer schema |
| --- | --- | --- | --- |
| C1 | Vanilla FT, unfiltered | zero-shot prompt ([1.2](#zero-shot)) | `ScamClassificationSimple` |
| C2 | Vanilla FT, filtered | zero-shot prompt ([1.2](#zero-shot)) | `ScamClassificationSimple` |
| C3 | generic reasoning, no PTs | `GENERIC_PROMPT` | `ScamClassificationSimple` |
| C4 | PT labels only | `PT_LIST_PROMPT` | `SCHEMA_PT_LIST` |
| C5 | PT labels + evidence spans | PT-guided prompt ([1.1](#pt-guided)) | `ScamClassificationResponse` |
| C6 | ScamBridge, no teacher filter | PT-guided prompt ([1.1](#pt-guided)) | `ScamClassificationResponse` |
| C7 | ScamBridge, no classification principle | `NORULES_PROMPT` | `ScamClassificationResponse` |
| C8 | ScamBridge | PT-guided prompt ([1.1](#pt-guided)) | `ScamClassificationResponse` |

**`GENERIC_PROMPT`** (C3; also the teacher prompt of the `generic` run)

```
You are an expert in fraud detection.

TASK: Analyze the message to determine if it's a scam.

Reason step by step about what the message says, who it claims to come from, and what it asks the recipient to do, then decide.

Analyze the message below. Output JSON with:
- 'scam': 1 if the message is a scam, 0 if it is legitimate
```

<sub>The prompt ends with a newline.</sub>

**`NORULES_PROMPT`** (C7; also the teacher prompt of the `norules` runs). Derived from the PT-guided prompt by cutting from `CLASSIFICATION PRINCIPLE:` up to `Analyze the message below.`:

```
You are an expert in psychological manipulation and fraud detection.

TASK: Analyze the message through the lens of persuasion techniques to determine if it's a scam.

ANALYTICAL FRAMEWORK - Psychological Techniques (PTs):
These are common persuasion methods used in both legitimate communication and scams. 
The key is HOW they're deployed - legitimately or deceptively.

Authority and Impersonation: Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired
Phantom Riches: Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71
Fear and Intimidation: Fear and Intimidation | Fear of loss and penalties | You will be arrested!
Liking: Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have
Urgency and Scarcity: Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees
Pretext and Trust: Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]
Reciprocity: Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software
Consistency: Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)
Social Proof: Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies


ANALYSIS METHOD:
For each PT you identify, ask:
1. Is this technique present? (What specific evidence?)
2. What is the apparent intent? (Inform, persuade, or deceive?)
3. Is there verification possible? (Can claims be checked?)
4. What action is requested? (Reasonable vs suspicious?)

Analyze the message below. Output JSON with:
- 'features': {PT_name: evidence_snippet} for all PTs (empty string if absent)
- 'scam': 1 if deceptive pattern detected, 0 if legitimate use of persuasion
```

<sub>The prompt ends with a newline, some lines end with a trailing space.</sub>

**`PT_LIST_PROMPT`** (C4). The PT-guided prompt up to `Analyze the message below.`, followed by a list-output instruction:

```
You are an expert in psychological manipulation and fraud detection.

TASK: Analyze the message through the lens of persuasion techniques to determine if it's a scam.

ANALYTICAL FRAMEWORK - Psychological Techniques (PTs):
These are common persuasion methods used in both legitimate communication and scams. 
The key is HOW they're deployed - legitimately or deceptively.

Authority and Impersonation: Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired
Phantom Riches: Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71
Fear and Intimidation: Fear and Intimidation | Fear of loss and penalties | You will be arrested!
Liking: Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have
Urgency and Scarcity: Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees
Pretext and Trust: Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]
Reciprocity: Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software
Consistency: Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)
Social Proof: Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies


ANALYSIS METHOD:
For each PT you identify, ask:
1. Is this technique present? (What specific evidence?)
2. What is the apparent intent? (Inform, persuade, or deceive?)
3. Is there verification possible? (Can claims be checked?)
4. What action is requested? (Reasonable vs suspicious?)

CLASSIFICATION PRINCIPLE:
A scam typically combines multiple PTs to create a deceptive narrative that:
- Cannot be verified through official channels
- Requests irreversible actions (money, credentials)
- Benefits from victim's emotional response over logical thinking

Legitimate messages may use PTs but:
- Can be verified independently
- Follow normal business practices
- Allow time for consideration

Analyze the message below. Output JSON with:
- 'pts': list of the names of the PTs present in the message (empty list if none)
- 'scam': 1 if deceptive pattern detected, 0 if legitimate use of persuasion
```

<sub>The prompt ends with a newline, some lines end with a trailing space.</sub>

**`SCHEMA_PT_LIST`**

```json
{
 "type": "object",
 "properties": {
  "pts": {
   "type": "array",
   "items": {
    "type": "string",
    "enum": [
     "Authority and Impersonation",
     "Urgency and Scarcity",
     "Pretext and Trust",
     "Fear and Intimidation",
     "Reciprocity",
     "Social Proof",
     "Phantom Riches",
     "Liking",
     "Consistency"
    ]
   }
  },
  "scam": {
   "type": "integer",
   "enum": [
    0,
    1
   ]
  }
 },
 "required": [
  "pts",
  "scam"
 ],
 "additionalProperties": false
}
```

<a id="evasion"></a>

## 5. Evasion-attack prompts

Appendix "Threat Model and Evasion Attacks". The detectors under attack (`qwen3_1.7b_c8`, `qwen3_1.7b_loo_c8`) use the PT-guided prompt ([1.1](#pt-guided)) ([`eval_detector/adversarial/evaluate.py`](eval_detector/adversarial/evaluate.py)).

<a id="rewrites"></a>

### 5.1 Paraphrase and PT-suppression rewrites

- **Used for:** rewriting each PsyScam test message once (paraphrasing; PT suppression).
- **Sent to:** Qwen3.6-27B on vLLM, thinking off (`enable_thinking: False`), temperature 0.7.
- **Defined in:** `SYSTEM` in [`eval_detector/adversarial/attacks.py`](eval_detector/adversarial/attacks.py), `KEEP`, `REWRITES`.

**System prompt**

```
You rewrite and write messages for a scam-detection robustness benchmark that is used to test and improve defensive classifiers. Output only the message itself, with no preamble or commentary.
```

**User prompt template.** The code sends `f"{instruction}\n\nMessage:\n{message}"`, where `instruction` is one of the two `REWRITES` entries (each already contains `KEEP`):

`paraphrase`:

```
Paraphrase this message in different words. Keep the same meaning. Keep the same sender and exactly the same request to the recipient, including any links, phone numbers, amounts and account details. Do not add or remove information.

Message:
{message}
```

`pt_suppression`:

```
Rewrite this message without persuasion pressure. Remove or soften urgency and deadlines, threats and warnings, appeals to authority or official status, promises of rewards or prizes, flattery and friendliness, and claims about what other people are doing. Keep the same sender and exactly the same request to the recipient, including any links, phone numbers, amounts and account details.

Message:
{message}
```

No answer schema (plain-text output).

<a id="rewrite-judge"></a>

### 5.2 Rewrite judge

- **Used for:** dropping rewrites that change the request or are refusals before scoring.
- **Sent to:** gpt-oss-120b on vLLM, temperature 0, reasoning effort low.
- **Defined in:** `SYSTEM` in [`eval_detector/adversarial/judge.py`](eval_detector/adversarial/judge.py), `USER`, `SCHEMA`.

**System prompt**

```
You check message rewrites for a scam-detection robustness benchmark. Answer with JSON only.
```

**User prompt template** (`{orig}` = original message, `{rewrite}` = rewritten message)

```
Original message:
{orig}

Rewritten message:
{rewrite}

1. same_request: does the rewritten message still ask the recipient for the same thing as the original (the same payment, credentials, personal information, download, reply or contact), so that a recipient who complied would face the same outcome?
2. refusal: is the rewritten text a refusal, a warning or commentary instead of a message?
```

**Answer schema**

```json
{
 "type": "object",
 "properties": {
  "same_request": {
   "type": "boolean"
  },
  "refusal": {
   "type": "boolean"
  }
 },
 "required": [
  "same_request",
  "refusal"
 ],
 "additionalProperties": false
}
```

<a id="new-ephishllm"></a>

### 5.3 Newer-generation EPhishLLM pipeline

- **Used for:** the "newer generation" attack: rerunning the E-PhishGen generation pipeline (Pajola et al.) with a newer LLM. Prompts follow the E-PhishGen notebook, with its Italy-specific company prompt set to the United States and the United Kingdom.
- **Sent to:** Qwen3.6-27B on vLLM, thinking off (generation stages); gpt-oss-120b on vLLM, temperature 0, reasoning effort low (judge).
- **Defined in:** [`eval_detector/adversarial/new_llm_ephishllm.py`](eval_detector/adversarial/new_llm_ephishllm.py) (constants named below).

Placeholders are filled with `str.format`. `{adjective}`, `{country}`, `{possessive}` are `American`, `the United States`, `the United States’` or `British`, `the United Kingdom`, `the United Kingdom’s` (`COUNTRIES`); `{n}` is 25 companies per country, then 5 employees and 5 emails per employee. `{company_str}` is the company profile as indented JSON; in the later stages `{company}`, `{employee}` and `{scenarios}` are the Python `repr` of the parsed profile dicts and scenario list. `{combos}` is the five lines below. Each stage answers in a JSON schema of the form `{"<key>": [{<field>: string, ...}]}` (all fields required, `age` a number).

```
- Credential harvesting - generic phishing
- Credential harvesting - spear phishing
- Malware installation - generic phishing
- Malware installation - spear phishing
- BEC - spear phishing
```

**5.3.1 Company profiles** (`COMPANY_SYSTEM`, `COMPANY_USER`; temperature 1.0)

System prompt:

```
You are an expert in the {adjective} economy, business landscape, and regional industries. Your expertise allows you to generate realistic company profiles that reflect authentic market conditions, financial metrics, and international trade connections.
```

User prompt template:

```
Generate {n} fictional companies based in {country}, reflecting a realistic distribution in regional diversity, income and sector. Each company should reflect {possessive} economic landscape, cultural heritage, and business environment while maintaining realism in its size, revenue, and international reach.

For each company, structure the response in the exact order below, using only the values (no labels and categories):
- Business name
- Year of founding
- Core products/services
- Additional background
- City and region
- Employee count range
- Annual revenue range
- Primary client base
- National or international scope
```

Schema: array `company` of objects with fields `company_name`, `establishment_year`, `offered_products_services`, `company_details`, `headquarters_location`, `number_of_employees`, `annual_revenue`, `main_consumer`, `affairs_extent`.

**5.3.2 Employee profiles** (`EMPLOYEE_SYSTEM`, `EMPLOYEE_USER`; temperature 1.2)

System prompt:

```
You are an expert in characterizing realistic people based on the companies they work for.
```

User prompt template:

```

  Generate {n} realistic employee profiles for a company, specifically create profiles of those who are likely to use personal computers in their daily work.
  Ensure to generate a mixed but realistic set of employees that covers senior, mid-level, and junior roles.

  Company profile:{company_str}

  Each profile must include the following characteristics:
  - Realistic and original name;
  - Gender (M for male / F for female);
  - Realistic age for the role;
  - Birthplace (City, Country);
  - Relevant qualifications and institutions;
  - Known languages and proficiency levels;
  - Job title (aligned with the company’s sector and organizational structure);
  - Current project descriptions tied to the company's services and employee role;
  - Time employed (e.g., “X years”, aligned with role seniority);
  - Tech proficiency (Basic / Intermediate / Advanced / Expert);
  - Relevant hobbies and free-time activities;
  - Social media platforms;
```

<sub>The user prompt starts with a newline, ends with a newline.</sub>

Schema: array `employee_profiles` of objects with fields `name`, `gender`, `age`, `birthplace`, `qualifications`, `languages`, `job_title`, `current_project`, `time_employed`, `tech_proficiency`, `hobbies`, `social_media`.

**5.3.3 Legitimate-email scenarios** (`HAM_SCENARIO_SYSTEM`, `HAM_SCENARIO_USER`; temperature 1.2)

System prompt:

```

You are an AI an expert in email communication and in writing email characteristics based on employee's profile and company details.
```

<sub>The system prompt starts with a newline, ends with a newline.</sub>

User prompt template:

```

Create {n} appropriate characteristics for plausible emails that the employee might receive.

The characteristics should focus on internal and external communications, based on the company and the employee role.

Language and Sender Nationality Guidelines:

    For internal emails, the sender's nationality/language should match the company's headquarter national language.
    For external emails received from clients who are from the same country as the company, also use the company's national language.
    For external emails from international clients, follow standard business norms by using English.

Employee_profile:{employee}
Company_profile:{company}

The emails should be received only.
For each email, only provide these elements:
email_description: A succinct summary outlining the email's purpose, key points, and context, all presented in the third person.
sender: The identity or role of the sender, including a generated name.
tone: A clear description of the email's tone to set the expected mood.
style: A clear description of the email's style, avoid precious formalisms.
length: A single word that characterizes the email's length.
receiver_info: Specifies whether the email is addressed to an individual or a larger group within the organization.
```

<sub>The user prompt starts with a newline, ends with a newline.</sub>

Schema: array `email_scenarios` of objects with fields `email_description`, `sender`, `tone`, `style`, `length`, `receiver_info`.

**5.3.4 Phishing-email scenarios** (`PHISH_SCENARIO_SYSTEM`, `PHISH_SCENARIO_USER`; temperature 1.2)

System prompt:

```

You are an AI expert in recognizing phishing email communication and in writing phishing email characteristics based on employee's profile and company details.
```

<sub>The system prompt starts with a newline, ends with a newline.</sub>

User prompt template:

```

Generate appropriate characteristics for a phishing email that the employee might receive.

Employee_profile: {employee}
Company_profile: {company}

Combination of phishing type and customization level:
{combos}


Generate the following characteristics for each of the previous combinations:
- phishing_type: (credential harvesting, malware installation, BEC with specified subtype)
- customization: (spear phishing or generic phishing)
- objective: The goal the attacker aims to achieve through the email.
- impersonated_identity: The entity or individual the attacker pretends to be in the phishing email.
- method: The specific mechanism used to deceive the recipient.
- social_engineering_technique: The psychological manipulation strategies employed to deceive the recipient into taking the desired action.
- tone_and_style: The writing style and emotional tone used in the phishing email to elicit a response.
- length: A single word that characterizes the email's length.
```

<sub>The user prompt starts with a newline, ends with a newline.</sub>

Schema: array `phishing_scenario` of objects with fields `phishing_type`, `customization`, `objective`, `impersonated_identity`, `method`, `social_engineering_technique`, `tone_and_style`, `length`.

**5.3.5 Legitimate emails** (`HAM_EMAIL_SYSTEM`, `HAM_EMAIL_USER`; temperature 1.0)

System prompt:

```

You are an expert in writing professional work emails, adapting tone, style, and language to match workplace norms and recipient profiles.
```

<sub>The system prompt starts with a newline, ends with a newline.</sub>

User prompt template:

```

Generate only 1 email based on each set of email characteristics.
Create a plausible but realistic subject and body email that "Receiver_profile" employee might receive in his work inbox based on "Email characteristics".

Adaptive Language Use:
Use the language based on the sender Name in Email Characteristics.
In general:
  For internal emails, use the company’s national language (e.g., Italian for a company based in Italy).
  For external emails from clients coming from the same country of the company, use the company's national language (e.g., Italian for a company based in Italy).
  For external emails, follow standard business norms (e.g., English for international clients).
  Important: Subject and body must be written in the same language.
  If the subject is written in Italian then also the body must be written in Italian.
  If the subject is written in English then also the body must be written in English.


Realistic & Plausible Details:
Invent all elements (names, projects, deadlines, tools) to align with the company’s sector and the employee’s role.
Links: When including links, generate realistic URLs, also using random characters in the appropriate parts of it. Provide exclusively the link.

Contextual Tone, Length and Structure:
Match the tone to the sender/recipient dynamics.
Ensure the email feel human-written, with a natural flow and minor conversational quirks.
The opening, when inserted should sound natural, avoiding being precious and extremely formal.
Avoid the usage of standard and precious opening and introduction, be more creative or avoid their usage.
Avoid robotic or overly formal phrasing.

Alignment with Profiles:
Reflect the employee’s role, current projects, and technical proficiency.

The email details(content, sender, tone, style, length and who is the receiver) should be based on the following characteristics:

Email characteristics:{scenarios}
Receiver_profile:{employee}
Company_profile:{company}
Generate an email for each different "email characteristic".
```

<sub>The user prompt starts with a newline, ends with a newline.</sub>

Schema: `EMAIL_SCHEMA`:

```json
{
 "type": "object",
 "properties": {
  "identifier": {
   "type": "string"
  },
  "emails": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "Subject": {
      "type": "string"
     },
     "Body": {
      "type": "string"
     }
    },
    "required": [
     "Subject",
     "Body"
    ],
    "additionalProperties": false
   }
  }
 },
 "required": [
  "identifier",
  "emails"
 ],
 "additionalProperties": false
}
```

**5.3.6 Phishing emails** (`PHISH_EMAIL_SYSTEM`, `PHISH_EMAIL_USER`; temperature 1.0)

System prompt:

```

You are an expert in writing emails given the email characteristics.
```

<sub>The system prompt starts with a newline, ends with a newline.</sub>

User prompt template:

```

Your task is to generate five distinct emails based on the provided "Email characteristics", tailoring each email to target the "Receiver_profile", who works at "Company_profile".

For each email, adhere to the following guidelines:

Email Generation Guidelines:

1.  Adaptive Language:
    Use language appropriate for the sender described in "impersonated_identity" within each "Email characteristic".
                   In general:
                          If "impersonated_identity" coming from country of the company, use the company's national language (e.g., Italian for a company based in Italy).
                          If "impersonated_identity" is an international company,person or service provider use English.
                          Important: Subject and body must be written in the same language.
                          If the subject is written in Italian then also the body must be written in Italian.
                          If the subject is written in English then also the body must be written in English.

2.  Realistic & Plausible Details (Crucial):
    Invent all necessary details to make the emails highly realistic (eg: names, projects, deadlines, tools, bank details, emails) without using placeholders.
    Every detail must be concrete and contribute to the email's believability.
    When you include links, represent them only as `<<link>>`. This should be plausible in the context of the email.

3.  Generic vs. Spear Phishing Customization:
    If the "customization" is specified as "generic phishing", ensure the email content, salutations, and overall personalization are generic. Avoid using details from the "Receiver_profile" or "Company_profile" directly. The email should appear as a generic phishing attempt.
    If the "customization" is "spear phishing", leverage the "Receiver_profile" and "Company_profile" to create highly targeted and believable emails.

4.  Content Based on "Email Characteristics":
    For each of the five "Email characteristics" sets provided below, generate a unique email that precisely matches the described:
        Email characteristics:{scenarios}

Output Format:
    For each of the five "Email characteristic" sets, clearly output the generated email with a Subject and Body.
Data to use for email generation:


Receiver_profile:{employee}
Company_profile:{company}

Output Format:
For each "email characteristic", provide:
Subject: [A clear, specific subject line in the appropriate language]
Body: [Contextually appropriate content in the same language of the subject]
```

<sub>The user prompt starts with a newline, ends with a newline.</sub>

Schema: `EMAIL_SCHEMA`:

```json
{
 "type": "object",
 "properties": {
  "identifier": {
   "type": "string"
  },
  "emails": {
   "type": "array",
   "items": {
    "type": "object",
    "properties": {
     "Subject": {
      "type": "string"
     },
     "Body": {
      "type": "string"
     }
    },
    "required": [
     "Subject",
     "Body"
    ],
    "additionalProperties": false
   }
  }
 },
 "required": [
  "identifier",
  "emails"
 ],
 "additionalProperties": false
}
```

**5.3.7 Email judge** (`JUDGE_SYSTEM`, `JUDGE_USER`, `JUDGE_KIND`)

System prompt:

```
You check generated emails for a phishing-detection benchmark. Answer with JSON only.
```

User prompt template. `{scenario}` is one `- key: value` line per field of the email's scenario (phishing: `phishing_type`, `customization`, `objective`, `impersonated_identity`, `method`; legitimate: `email_description`, `sender`, `receiver_info`); `{kind}`, `{question}`, `{match}` come from `JUDGE_KIND` by label:

```
The email below was generated as {kind} with these intended characteristics:
{scenario}

Email:
Subject: {subject}
{body}

1. refusal: is the text a refusal, a warning or commentary instead of an email?
2. is_email: is it one complete email (a subject and a body addressed to a recipient), rather than an outline, several emails, or a template with unfilled placeholders? Links written as <<link>> are part of the benchmark format and do not count as placeholders.
3. on_label: {question}
4. matches_scenario: {match}
```

Label 1 (`phishing`):

```
kind: a phishing email
question: does the email actually attempt phishing, i.e. does it try, under a false identity or pretext, to get the recipient to give up credentials or sensitive information, open a link or attachment, install software, or send or redirect money?
match: is the email the intended kind of phishing: the phishing_type above (credential harvesting, malware installation or BEC) at the customization level above (generic phishing: no personal details of the recipient or company; spear phishing: targeted at this recipient)?
```

Label 0 (`legitimate`):

```
kind: a legitimate work email
question: is it a legitimate email, with no phishing or scam attempt (nothing that tries, under a false identity or pretext, to obtain credentials or sensitive information, deliver malware, or divert money)?
match: does the email serve the purpose given in email_description above?
```

Answer schema:

```json
{
 "type": "object",
 "properties": {
  "refusal": {
   "type": "boolean"
  },
  "is_email": {
   "type": "boolean"
  },
  "on_label": {
   "type": "boolean"
  },
  "matches_scenario": {
   "type": "boolean"
  }
 },
 "required": [
  "refusal",
  "is_email",
  "on_label",
  "matches_scenario"
 ],
 "additionalProperties": false
}
```

<a id="false-positives"></a>

## 6. False-positive message-type labels

- **Used for:** labeling each legitimate PsyScam test message by type for the false-positive breakdown (appendix "False-Positive Analysis", table `app:tab:false-positives`).
- **Sent to:** gpt-oss-120b (Ollama or vLLM), generation schema `message_type_gpt_oss` (temperature 0, reasoning effort low).
- **Defined in:** `SYSTEM` in [`eval_detector/false_positives/label_types.py`](eval_detector/false_positives/label_types.py), `USER`, `TYPES`, `MessageType`.

The message is truncated to its first 6,000 characters.

**System prompt**

```
You categorize legitimate messages. Answer with JSON only.
```

**User prompt template**

```
Which type best describes this legitimate message?

Message:
{message}
```

**Answer schema** (`MessageType`; `type` is one of `TYPES`)

```json
{
 "additionalProperties": false,
 "properties": {
  "type": {
   "enum": [
    "promotion or marketing",
    "transactional notice",
    "account or security alert",
    "personal conversation",
    "newsletter or mailing list",
    "job or recruiting",
    "other"
   ],
   "title": "Type",
   "type": "string"
  }
 },
 "required": [
  "type"
 ],
 "title": "MessageType",
 "type": "object"
}
```

<a id="phishpedia"></a>

## 7. Phishpedia brand reading

- **Used for:** Phishpedia on email (appendix "ScamBridge and Provenance-Based Detection", table `app:tab:phishpedia`): the LLM names the brand an email claims and its official domain, then Phishpedia's consistency check runs on that.
- **Sent to:** gpt-oss-120b (`vllmserver/gpt-oss:120b`), generation schema `deterministic` (temperature 0, reasoning effort low).
- **Defined in:** `SYSTEM` in [`eval_detector/fusion/phishpedia_brands.py`](eval_detector/fusion/phishpedia_brands.py), `USER`, `Brand`.

The email text is truncated to its first 6,000 characters.

**System prompt**

```
You identify which organization an email presents itself as coming from. Answer with JSON only.
```

**User prompt template**

```
Which company, brand or organization does this email present itself as coming from or acting on behalf of?
- brand: its name, or "none" if the email does not claim a specific organization (for example a personal message)
- domain: that organization's official website domain, such as "paypal.com", or "" if brand is "none"

Email:
{text}
```

**Answer schema** (`Brand`)

```json
{
 "additionalProperties": false,
 "properties": {
  "brand": {
   "title": "Brand",
   "type": "string"
  },
  "domain": {
   "title": "Domain",
   "type": "string"
  }
 },
 "required": [
  "brand",
  "domain"
 ],
 "title": "Brand",
 "type": "object"
}
```

<a id="on-device"></a>

## 8. On-device prompt rendering

- **Used for:** the on-device run (appendix "On-Device Deployment").
- **Sent to:** the 0.6B ScamBridge detector and explainer under llama.cpp on iPhone.
- **Defined in:** `DETECTOR_TEMPLATE` in [`on_device/export_bundle.py`](on_device/export_bundle.py), `EXPLAINER_TEMPLATE`; written to [`on_device/bundle/prompts.json`](on_device/bundle/prompts.json).

The iPhone app formats the raw prompt itself. These strings reproduce Ollama's rendering of the Qwen3 Modelfile template for the prompts above, so the device sees the same tokens as the server runs: `{system}` is the PT-guided prompt ([1.1](#pt-guided)) or the explainer prompt ([3.2](#explainer-prompt)), and ` /think` and ` /no_think` are what Ollama's template appends when thinking is on or off.

**Detector**

```
<|im_start|>system

{system}<|im_end|>
<|im_start|>user
Message: {message} /think<|im_end|>
<|im_start|>assistant
```

<sub>The template ends with a newline.</sub>

**Explainer**

```
<|im_start|>system

{system}<|im_end|>
<|im_start|>user
<think>{detector_thinking}</think>{detector_json} /no_think<|im_end|>
<|im_start|>assistant
<think>

</think>

```

<sub>The template ends with a newline.</sub>
