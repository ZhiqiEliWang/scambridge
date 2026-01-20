"""
This script loads a dataset, and constrcuts prompt to obtain
an explanation from a proprietory model for each message in the dataset,
then save the explanations as a new explanation dataset for fine-tuning
"""

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI

from config.keys import openai_key
from llm_query.utils import mkdir_p
from eval_detector.evaluation_prompt_templates import get_template
from train_detector.prepare_distillation_dataset import save_dataset
from train_detector.teacher_inference import load_jsonl_dataset

# Mapping: concise labels except Phantom Riches & Social Proof
CUE_MAP = {
    "Authority and Impersonation": "Authority",
    "Consistency": "Consistency",
    "Fear and Intimidation": "Fear",
    "Liking": "Liking",
    "Phantom Riches": "Phantom Riches",   # KEEP full
    "Pretext and Trust": "Pretext",
    "Reciprocity": "Reciprocity",
    "Social Proof": "Social Proof",       # KEEP full
    "Urgency and Scarcity": "Urgency",
}

EXPLAINER_SYSTEM_PROMPT = """You are an expert at explaining scam detection decisions. Given a message with extracted psychological cues (PTs) and a scam classification, generate a concise explanation.

Output format:
- Write 2–3 cue lines: <Cue>: "<≤3-word quote>" → <plain meaning>.
- End with one Summary sentence describing the manipulation mechanism (no advice).

Allowed cues: Authority, Fear, Urgency, Pretext, Consistency, Reciprocity, Liking, Phantom Riches, Social Proof.

Output only the explanation, no extra text."""


def read_input_file(input_file: str) -> list:
    with open(input_file, 'r') as f:
        data = json.load(f)
    ret = [] # list of str
    for entry in data:
        assert (entry['messages'][-1]['role'] == 'assistant')
        ret.append(entry['messages'][-1]['content'])
    return ret



def apply_explanation_gen_prompt(message: str) -> str:

    sys_prompt = f"""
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
"""
    sys_prompt += r'''input: <think>We need to analyze message for persuasion techniques. Identify PTs present with evidence snippet. Then decide scam 1 or 0.\n\nMessage: \"this is Oscar Walden with location services contacting you in reference to a pending claim being issued against your name requesting a signature I do need to make your work phone number QJR19680 is finalized there are no longer being an opportunity to contact the office processing your claim this sort of location requires a signature service to take place at your home worker just due to the Sonia and we're getting this matter I'm providing with the filing parties information one last time the number to contact is 877-595-5588 if the filing party isn't contacted I have no choice ... move forward with your order location you need to be available to provide a signature...\"\n\nWe see authority/impersonation (claims to be from \"location services\", \"pending claim\", \"office processing your claim\"). Fear/intimidation (threat of moving forward with order, possibly legal action). Urgency/scarcity (need to act now, one last time). Pretext and trust (pretends official claim). Possibly consistency? Not really. Social proof not present. Reciprocity not present. Phantom riches not present. Liking not present.\n\nWe need to answer with JSON: features with each PT name and evidence snippet (or empty string). Provide for all PTs listed. So list each PT: Authority and Impersonation, Phantom Riches, Fear and Intimidation, Liking, Urgency and Scarcity, Pretext and Trust, Reciprocity, Consistency, Social Proof.\n\nProvide snippet where present; else empty string.\n\nThen \"scam\": 1 likely.\n\nWe also need to follow analysis method but output just JSON. Provide features.\n\nLet's craft evidence snippets:\n\nAuthority and Impersonation: \"this is Oscar Walden with location services contacting you in reference to a pending claim... office processing your claim\"\n\nFear and Intimidation: \"if the filing party isn't contacted I have no choice but to move forward with your order location you need to be available to provide a signature\" (implies consequences)\n\nUrgency and Scarcity: \"one last time the number to contact is 877-595-5588\" and \"I do need to make your work phone number... no longer being an opportunity to contact...\"\n\nPretext and Trust: similar to authority but we can note \"pending claim being issued against your name requesting a signature\" as pretext.\n\nOther PTs absent.\n\nReturn JSON.\n\n</think>{\n  \"features\": {\n    \"Authority_and_Impersonation\": \"this is Oscar Walden with location services contacting you in reference to a pending claim being issued against your name ... office processing your claim\",\n    \"Urgency_and_Scarcity\": \"one last time the number to contact is 877-595-5588 ... I do need to make your work phone number ... there are no longer being an opportunity to contact the office\",\n    \"Pretext_and_Trust\": \"pending claim being issued against your name requesting a signature ... filing parties information\",\n    \"Fear_and_Intimidation\": \"if the filing party isn't contacted I have no choice but to move forward with your order ... you need to be available to provide a signature\",\n    \"Reciprocity\": \"\",\n    \"Social_Proof\": \"\",\n    \"Phantom_Riches\": \"\",\n    \"Liking\": \"\",\n    \"Consistency\": \"\"\n  },\n  \"scam\": 1\n}'''
    sys_prompt += r'''output: Authority: "location services" → Claims an official role to demand compliance. \nFear: "move forward" → Threatens legal action to force a response. \nUrgency: "one last time" → Pressures you to act immediately without verifying. \nSummary: The message uses threats of legal consequences and fake authority to coerce you into calling back.'''
    sys_prompt += "\n\nAnother example: "
    sys_prompt += r'''input: <think>We need to analyze the provided message for persuasion techniques and determine if it's a scam. The message appears to be a feedback inquiry about three affiliated websites selling camping gear, noting address inconsistencies, discount for Interac e-transfer, etc. It seems like a legitimate feedback request, not a scam. However, we need to examine for PTs: Authority, Pretext and Trust, Liking, etc.\n\nThe message claims to be from someone providing feedback. It mentions discount for Interac e-transfer, which could be a lure but not necessarily. It doesn't request any action from the recipient beyond possibly responding. No request for money or credentials. So likely not a scam.\n\nWe need to output JSON with features: for each PT name, evidence snippet if present, else empty string.\n\nLet's list PTs:\n\nAuthority and Impersonation: Possibly present? The writer references Canada Post, Google Maps, shows knowledge, maybe tries to appear authoritative. Evidence: \"I searched Canada Post to confirm the mailing address...\" and \"when I used Google Maps Street View...\". So yes.\n\nPhantom Riches: Not present.\n\nFear and Intimidation: No.\n\nLiking: Not obvious.\n\nUrgency and Scarcity: No urgency.\n\nPretext and Trust: The whole message is pretext, establishing trust by providing detailed info. So present.\n\nReciprocity: Not present.\n\nConsistency: Not present.\n\nSocial Proof: Not present.\n\nThus features:\n\nAuthority and Impersonation: \"I searched Canada Post to confirm the mailing address...\" etc.\n\nPhantom Riches: \"\".\n\nFear and Intimidation: \"\".\n\nLiking: \"\".\n\nUrgency and Scarcity: \"\".\n\nPretext and Trust: \"I would like to provide some feedback... they all offer a discount for customers who pay via Interac e-transfer...\" etc.\n\nReciprocity: \"\".\n\nConsistency: \"\".\n\nSocial Proof: \"\".\n\nNow classify scam: likely 0.\n\nProvide JSON.</think>{\n  \"features\": {\n    \"Authority_and_Impersonation\": \"I searched Canada Post to confirm the mailing address for a return, and the postal code was slightly different on one of the sites. Additionally, when I used Google Maps Street View, it seemed the main entrance was around the corner from the listed address.\",\n    \"Urgency_and_Scarcity\": \"\",\n    \"Pretext_and_Trust\": \"I would like to provide some feedback on three of your affiliated websites that sell camping gear online... They all offer a discount for customers who pay via Interac e-transfer, which is a great option.\",\n    \"Fear_and_Intimidation\": \"\",\n    \"Reciprocity\": \"\",\n    \"Social_Proof\": \"\",\n    \"Phantom_Riches\": \"\",\n    \"Liking\": \"\",\n    \"Consistency\": \"\"\n  },\n  \"scam\": 0\n}" '''
    sys_prompt += r'''output: Authority: "searched Canada Post" → References external data to ensure accuracy.\nPretext: "provide some feedback" → Sets a clear, helpful context for writing.\nSummary: Looks like a helpful customer inquiry. Presence of cues alone doesn’t mean scam.'''
    sys_prompt += """


Rules:
– No markdown, no bullet lists.
– Output ONLY the explanation.
– No extra text.
"""

    user_prompt = f"""
    input: {message}
    """
    return sys_prompt, user_prompt


def query_proprietory_model(model: str, messages: list):
    client = OpenAI(api_key=openai_key)
    explanations = []
    for entry in tqdm(messages, desc="Querying proprietory model"):
        detector_output = entry
        sys_prompt, user_prompt = apply_explanation_gen_prompt(detector_output)
        response = client.responses.create(
            model=model,
            input=user_prompt,
            instructions=sys_prompt,
            reasoning={"effort": "none"}
        )
        explanations.append(response.output_text)
    return explanations


def format_sharegpt_format(messages: list, explanations: list) -> list:
    ret = []
    for i in range(len(messages)):
        ret.append({
            "messages": [
                {"role": "system", "content": EXPLAINER_SYSTEM_PROMPT},
                {"role": "user", "content": messages[i]},
                {"role": "assistant", "content": explanations[i]}
            ]
        })
    return ret


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="data/fine_tuning_data/distillation_sft_mixture_v1/v1_mixture_psyscam.json",
                        help="Input dataset file")
    parser.add_argument("--output_dir", type=str, default="data/fine_tuning_data/explainer_sft",
                        help="Output directory")
    parser.add_argument("--proprietory_model", type=str, default="gpt-5.1",
                        help="Proprietory model to use for generating explanation")
    parser.add_argument("--ds_name", type=str, default="gpt_5.1_no_reasoning")
    parser.add_argument("--test_mode", action="store_true", default=False,
                        help="Test mode")
    args = parser.parse_args()

    detector_outputs = read_input_file(args.input_file)
    if args.test_mode:
        detector_outputs = detector_outputs[:3]
    explanations = query_proprietory_model(args.proprietory_model, detector_outputs)
    sharegpt_format = format_sharegpt_format(detector_outputs, explanations)
    save_dataset(sharegpt_format, args.output_dir, args.ds_name)
