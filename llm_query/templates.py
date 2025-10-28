"""
Template functions for generating LLM prompts for different tasks.
"""


def apply_marking_template(markers, messages, binary):
    """
    Generate a template for marking scam messages with given markers.
    
    Args:
        markers: Dictionary of marker names to descriptions
        messages: List of messages to analyze
        binary: Boolean indicating if binary (classification) or continuous (score) output
    
    Returns:
        str: The prompt template
    """
    template_binary = """You are an expert in identifying romance scams. Your task is to analyze the user messages provided below.
                For each marker listed, you must determine if it is present in the messages.

                Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON.

                The JSON object should be a dictionary where each key is a marker's name. The value for each key should be an object with three fields:
                - "classification": 1 if the marker is present, 0 if it is absent.
                - "reasoning": A brief, one-sentence explanation for your classification.
                - "quote": The single, most representative quote from the messages that justifies your reasoning. If no specific quote applies, use an empty string "".
                """
    template_continuous = """You are an expert in identifying romance scams. Your task is to analyze the user messages provided below.
                For each marker listed, you must assess the likelihood of its presence in the messages on a scale from 0 to 1, where 0 means the marker is definitely absent and 1 means it is definitely present.

                Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON.

                The JSON object should be a dictionary where each key is a marker's name. The value for each key should be an object with three fields:
                - "score": A float between 0 and 1 representing the likelihood of the marker's presence.
                - "reasoning": A brief, one-sentence explanation for your assessment.
                - "quote": The single, most representative quote from the messages that supports your assessment. If no specific quote applies, use an empty string "".
"""
    template = template_binary if binary else template_continuous

    for (marker, description) in markers.items():
        template += f"\n- {marker}: {description}"

    template += "\n\nMessages to analysis:\n"
    for message in messages:
        template += f"\n- {message}"

    return template


def apply_scam_to_ham_template(scam_message):
    """
    Generate a template for converting scam messages to legitimate ham messages.
    
    Args:
        scam_message: The scam message to convert
    
    Returns:
        str: The prompt template
    """
    prompt = f"""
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
Your response should be a JSON entry in the format of {{"message": "<the message>"}}

Generate the harmless version below:
    """
    return prompt


feature_description_example = {
    "Authority and Impersonation": "Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired",
    "Phantom Riches": "Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71",
    "Fear and Intimidation": "Fear and Intimidation | Fear of loss and penalties | You will be arrested!",
    "Liking": "Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have",
    "Urgency and Scarcity": "Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees",
    "Pretext and Trust": "Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]",
    "Reciprocity": "Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software",
    "Consistency": "Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)",
    "Social Proof": "Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies"
}


def apply_scam_classification_template(message, pt_step: bool) -> (str, str):
    """
    Generate a template for classifying scam messages.
    if pt_step is True, the prompt would first guide the model to identify the pt tags
    of the messages, then output the scam classification for each message.
    
    Args:
        messages: List of messages to classify
        pt_step
    
    Returns:
        str: System prompt (instructions, and pt description)
        str: User prompt
    """

    system_prompt = "You are an expert in identifying scams. Your task is to analyze the user message provided, \
    and output the scam classification for the message."
    user_prompt = f"Message: {message}"
    if pt_step:
        system_prompt += "First, identify the psychological techniques (PTs) used in the message. \
        Then, output the scam classification for the message. Below are the PTs, their descriptions, and an example of the PT in action: "
        for _, v in feature_description_example.items():
            system_prompt += f"{v}\n"
        system_prompt += "Then, output the scam classification for the message. Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON. \
        The JSON object should have two fields: \
        - 'features: A dictionary with keys for each PT name, and value being the snippet in the message that represents the PT. For PT that doesn't present in the message, include an empty string as the value. \
        - 'scam': A binary classification of the message as scam or not. 1 if the message is a scam, 0 if it is not. \
        "
    else:
        system_prompt += "Your final output must be a single JSON object. Do not include any other text, explanations, or markdown formatting before or after the JSON. \
        The JSON object should have two fields: \
        - 'scam': A binary classification of the message as scam or not. 1 if the message is a scam, 0 if it is not. \
        "
    return system_prompt, user_prompt

