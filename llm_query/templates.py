from pydantic import BaseModel, Field, ConfigDict
from typing import Dict, Union, List, Optional, Any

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

feature_description_example_improved = {
    "Authority and Impersonation": 
        "Authority and Impersonation | Claims to be from government, bank, tech company, or other authority | 'This is Officer Johnson from the IRS', 'Microsoft Tech Support calling', 'Your bank requires verification'",
    "Urgency and Scarcity": 
        "Urgency and Scarcity | Explicit time pressure or limited availability | 'Act within 24 hours', 'Only 3 spots left', 'Expires tonight', 'Immediate action required'",
    "Pretext and Trust": 
        "Pretext and Trust | Builds false credibility with specific but unverifiable claims | 'Your case number is X', 'According to our records', 'As discussed with your colleague', 'Following up on your request'",
    "Fear and Intimidation": 
        "Fear and Intimidation | Explicit threats of negative consequences | 'Account will be suspended', 'Legal action will be taken', 'You will be arrested', 'Lose access forever'",
    "Reciprocity": 
        "Reciprocity | Offers something first to create obligation | 'We've credited your account $50', 'Here's a free report', 'We've already shipped you', 'We've reserved this for you'",
    "Social Proof": 
        "Social Proof | Claims about what others are doing/saying | 'Thousands have already signed up', '9 out of 10 customers', 'Everyone in your area', 'Most people choose'",
    "Phantom Riches": 
        "Phantom Riches | Promises of large, unearned rewards | 'You've won $10,000', 'Earn $5000/week from home', 'Inheritance of 2 million', 'Free iPhone waiting'",
    "Liking": 
        "Liking | Excessive friendliness or personal connection attempts | 'I really want to help you personally', 'As a friend', 'I like your profile', 'We have so much in common'",
    "Consistency": 
        "Consistency | References previous commitment or starts small | 'Since you already agreed', 'Just need to confirm', 'One more step', 'To complete what you started'"
}

class Features(BaseModel):
    """Explicit PT features for OpenAI structured output compatibility."""
    model_config = ConfigDict(extra="forbid")
    
    Authority_and_Impersonation: str = Field(..., description="Evidence snippet for Authority and Impersonation PT, empty string if not present")
    Urgency_and_Scarcity: str = Field(..., description="Evidence snippet for Urgency and Scarcity PT, empty string if not present")
    Pretext_and_Trust: str = Field(..., description="Evidence snippet for Pretext and Trust PT, empty string if not present")
    Fear_and_Intimidation: str = Field(..., description="Evidence snippet for Fear and Intimidation PT, empty string if not present")
    Reciprocity: str = Field(..., description="Evidence snippet for Reciprocity PT, empty string if not present")
    Social_Proof: str = Field(..., description="Evidence snippet for Social Proof PT, empty string if not present")
    Phantom_Riches: str = Field(..., description="Evidence snippet for Phantom Riches PT, empty string if not present")
    Liking: str = Field(..., description="Evidence snippet for Liking PT, empty string if not present")
    Consistency: str = Field(..., description="Evidence snippet for Consistency PT, empty string if not present")

    def to_dict(self) -> Dict[str, str]:
        """Convert to dict with original PT names (spaces instead of underscores)."""
        return {
            "Authority and Impersonation": self.Authority_and_Impersonation,
            "Urgency and Scarcity": self.Urgency_and_Scarcity,
            "Pretext and Trust": self.Pretext_and_Trust,
            "Fear and Intimidation": self.Fear_and_Intimidation,
            "Reciprocity": self.Reciprocity,
            "Social Proof": self.Social_Proof,
            "Phantom Riches": self.Phantom_Riches,
            "Liking": self.Liking,
            "Consistency": self.Consistency,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, str]) -> "Features":
        """Create Features from dict with original PT names (spaces in keys)."""
        return cls(
            Authority_and_Impersonation=d.get("Authority and Impersonation", ""),
            Urgency_and_Scarcity=d.get("Urgency and Scarcity", ""),
            Pretext_and_Trust=d.get("Pretext and Trust", ""),
            Fear_and_Intimidation=d.get("Fear and Intimidation", ""),
            Reciprocity=d.get("Reciprocity", ""),
            Social_Proof=d.get("Social Proof", ""),
            Phantom_Riches=d.get("Phantom Riches", ""),
            Liking=d.get("Liking", ""),
            Consistency=d.get("Consistency", ""),
        )


class ScamClassificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    features: Features
    scam: int = Field(..., ge=0, le=1, description="1 if message is a scam, 0 if not")


# Simpler version without PT features
class ScamClassificationSimple(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    scam: int = Field(..., ge=0, le=1, description="1 if message is a scam, 0 if not")


def apply_scam_classification_template(message, pt_step: bool, feature_description: dict = feature_description_example) -> (str, str, BaseModel):
    """
    Generate a template for classifying scam messages. (v1)
    if pt_step is True, the prompt would first guide the model to identify the pt tags
    of the messages, then output the scam classification for each message.
    
    Args:
        messages: List of messages to classify
        pt_step
    Returns:
        str: System prompt (instructions, and pt description)
        str: User prompt
        BaseModel: The response schema
    """

    system_prompt = "You are an expert in identifying scams. Your task is to analyze the user message provided, \
    and output the scam classification for the message."
    user_prompt = f"Message: {message}"
    if pt_step:
        system_prompt += "First, identify the psychological techniques (PTs) used in the message. \
        Then, output the scam classification for the message. Below are the PTs, their descriptions, and an example of the PT in action: "
        for _, v in feature_description.items():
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
    if pt_step:
        return system_prompt, user_prompt, ScamClassificationResponse
    else:
        return system_prompt, user_prompt, ScamClassificationSimple

def apply_scam_classification_template_reduced_fp(message, pt_step: bool, feature_description: dict = feature_description_example) -> (str, str, BaseModel):
    """
    Unified template optimized to reduce false positives in both PT and non-PT modes (v2)
    """
    
    # Base instructions for both modes
    base_instructions = "You are an expert in identifying scams. \
Important: Most messages are legitimate. Be conservative in classification.\n\n"
    
    if pt_step:
        # PT as Evidence/Prior Approach
        system_prompt = base_instructions
        
        system_prompt += "You will use a two-step evidence-based approach.\n\n"
        
        # Step 1: Evidence gathering
        system_prompt += "STEP 1 - EVIDENCE GATHERING:\n\
First, identify psychological techniques (PTs) present in the message as evidence.\n\
Remember: These PTs appear in both scams AND legitimate messages (marketing, notifications, customer service):\n\n"
        
        for _, v in feature_description.items():
            system_prompt += f"{v}\n"
        
        # Step 2: Evidence-informed classification  
        system_prompt += "\n\nSTEP 2 - EVIDENCE-INFORMED CLASSIFICATION:\n\
After identifying PTs, use them as evidence (not proof) to inform your classification.\n\n\
Base rate: ~95% of messages are legitimate, only ~5% are scams.\n\n\
Consider:\n\
- Context: Are the PTs used deceptively or legitimately?\n\
- Intent: Does the message aim to deceive/harm or provide legitimate service?\n\
- Severity: How aggressive/manipulative is the PT usage?\n\
- Legitimate uses: Marketing deadlines, company representatives, testimonials are NORMAL\n\n\
Only classify as scam (1) if PTs are used with CLEAR DECEPTIVE INTENT:\n\
- Impersonation with request for sensitive info\n\
- Impossible promises (free money, prizes you didn't enter)\n\
- Threats combined with payment demands\n\
- Multiple high-risk PTs used manipulatively\n\n"
        
        system_prompt += "Output JSON with:\n\
- 'features': Dictionary with PT names as keys, snippets as values (empty string if not present)\n\
- 'scam': 1 ONLY for clear scams with deceptive intent, 0 for legitimate or uncertain\n\
Make sure to inlcude all the PTs in the features dictionary, even if the snippet is empty."
        
    else:
        # Constrained classification to reduce reasoning-induced FPR
        system_prompt = base_instructions
        
        system_prompt += "CLASSIFICATION GUIDELINES:\n\
- Default assumption: Message is legitimate\n\
- Only classify as scam (1) with CLEAR evidence of deception\n\
- Marketing, sales, and promotional messages are NOT scams\n\
- Urgency in business context is NORMAL (sales deadlines, limited offers)\n\n"
        
        system_prompt += "Clear scam indicators requiring multiple of:\n\
- Requests for passwords, SSN, credit card, or bank details\n\
- Claims of unexpected prizes/inheritance/money\n\
- Threats of arrest, deportation, or account closure\n\
- Obvious impersonation with suspicious requests\n\
- Grammar/spelling errors combined with money requests\n\
- Suspicious links with urgent action required\n\n"
        
        system_prompt += "When uncertain, classify as legitimate (0).\n\n"
        
        system_prompt += "Output ONLY a JSON object with:\n\
- 'scam': 1 for definite scam, 0 for legitimate/uncertain\n\
Do not overthink or find patterns that aren't clearly there."
    
    user_prompt = f"Message: {message}"
    
    if pt_step:
        return system_prompt, user_prompt, ScamClassificationResponse
    else:
        return system_prompt, user_prompt, ScamClassificationSimple


def apply_scam_classification_template_analytical(message, pt_step: bool, feature_description: dict = feature_description_example) -> (str, str, BaseModel):
    """
    PT as analytical framework, not checklist (v4)
    """
    
    if pt_step:
        system_prompt = """You are an expert in psychological manipulation and fraud detection.

TASK: Analyze the message through the lens of persuasion techniques to determine if it's a scam.

ANALYTICAL FRAMEWORK - Psychological Techniques (PTs):
These are common persuasion methods used in both legitimate communication and scams. 
The key is HOW they're deployed - legitimately or deceptively.

"""
        for pt_name, description in feature_description.items():
            system_prompt += f"{pt_name}: {description}\n"
        
        system_prompt += """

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
"""
        
    else:
        system_prompt = """You are an expert in identifying scams.
Determine if the message below is a scam (1) or legitimate (0).
Output JSON with 'scam' field only."""
    
    user_prompt = f"Message: {message}"
    
    if pt_step:
        return system_prompt, user_prompt, ScamClassificationResponse
    else:
        return system_prompt, user_prompt, ScamClassificationSimple


class EditedReasoningResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    edited_reasoning: str = Field(
        ..., 
        description="The corrected reasoning trace that leads to the correct classification and PT identification"
    )


class ReasoningCorrectionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    corrected_reasoning: str = Field(
        ..., 
        description="The modified reasoning trace. It should match the style/length of the original but logically conclude with the Ground Truth label and PTs."
    )
    corrected_pt_output: Any = Field(
        ..., 
        description="Dictionary with PT names as keys and evidence snippets/keywords as values. Empty string if PT not present"
    )

def apply_reasoning_correction_template(
    message: str, 
    original_reasoning: str, 
    ground_truth_label: int, 
    ground_truth_pts: List[str], 
    feature_description: Dict[str, str] = feature_description_example
) -> (str, str, BaseModel):
    """
    Template to surgically edit reasoning traces to align with GT while minimizing 
    distributional shift from the original model's output style.
    """
    
    gt_label_str = "SCAM (1)" if ground_truth_label == 1 else "LEGITIMATE (0)"
    
    # Format GT PTs
    if not ground_truth_pts:
        gt_pts_str = "None / No manipulative PTs"
    else:
        gt_pts_str = ", ".join(ground_truth_pts)

    system_prompt = "You are an expert model debugger and logic editor.\n"
    system_prompt += "Your task is to take an existing reasoning trace that led to an incorrect conclusion (or missed features) "
    system_prompt += "and edit it to align with the Ground Truth.\n\n"

    system_prompt += "Constraint: PRESERVE ORIGINAL STYLE\n"
    system_prompt += "- Do not completely rewrite the analysis from scratch.\n"
    system_prompt += "- Keep the original tone, structure, and valid observations.\n"
    system_prompt += "- Only modify the specific logical steps where the original reasoning deviated from the Ground Truth.\n"
    system_prompt += "- If the original reasoning correctly identified the context but failed the verdict, keep the context analysis and fix the verdict logic.\n\n"

    system_prompt += "REFERENCE - PSYCHOLOGICAL TECHNIQUES (PTs):\n"
    for pt_name, description in feature_description.items():
        system_prompt += f"- {pt_name}: {description}\n"
        
    system_prompt += "\nEDITING GUIDELINES:\n"
    system_prompt += "1. If GT is SCAM but original said LEGITIMATE: Find where the model dismissed a red flag. "
    system_prompt += "Change the text to acknowledge that flag as a deception indicator (specifically the GT PTs).\n"
    system_prompt += "2. If GT is LEGITIMATE but original said SCAM: Find where the model hallucinated a threat. "
    system_prompt += "Modify the text to explain why that feature is actually benign/standard in this context.\n"
    system_prompt += "3. PT Alignment: Ensure the final text explicitly cites the PTs listed in Ground Truth as evidence.\n\n"
    
    system_prompt += "OUTPUT FORMAT:\n"
    system_prompt += "You must output JSON with exactly two fields:\n"
    system_prompt += "1. 'corrected_reasoning' (string): The edited reasoning trace that aligns with the Ground Truth.\n"
    system_prompt += "   - Keep the original style, tone, and structure as much as possible\n"
    system_prompt += "   - Only modify the logical steps that led to the incorrect conclusion\n"
    system_prompt += "   - The reasoning should naturally lead to the Ground Truth label and PTs\n\n"
    system_prompt += "2. 'corrected_pt_output' (object): Dictionary mapping PT names to evidence from the message.\n"
    system_prompt += "   - Keys: PT names (exactly as listed in the reference list above)\n"
    system_prompt += "   - Values: Short text snippets or keywords from the message that demonstrate the PT\n"
    system_prompt += "   - For PTs present in Ground Truth: Include relevant evidence snippet from the message\n"
    system_prompt += "   - For PTs NOT present: Include the PT name as a key with empty string \"\" as value\n"
    system_prompt += "   - ALL PTs from the reference list must be included in this dictionary\n\n"
    
    user_prompt = f"Message: \"{message}\"\n\n"
    
    user_prompt += "--- ORIGINAL (FLAWED) REASONING ---\n"
    user_prompt += f"{original_reasoning}\n\n"
    
    user_prompt += "--- REQUIRED GROUND TRUTH ---\n"
    user_prompt += f"Correct Classification: {gt_label_str}\n"
    user_prompt += f"Correct PTs Present: {gt_pts_str}\n\n"
    
    user_prompt += "--- TASK ---\n"
    user_prompt += "Edit the Original Reasoning to support the Required Ground Truth. "
    user_prompt += "Keep the text as similar as possible to the original, changing only what is necessary for logical consistency.\n\n"
    
    user_prompt += "Output JSON with exactly two fields:\n"
    user_prompt += "- 'corrected_reasoning': The edited reasoning trace (string)\n"
    user_prompt += f"- 'corrected_pt_output': Dictionary with all PT names as keys. For PTs in Ground Truth, provide evidence snippets. For others, use empty string \"\".\n\n"
    
    user_prompt += "IMPORTANT: Do not include any other text, explanations, or markdown formatting (like ```json) before or after the JSON. Output only valid JSON."
    
    return system_prompt, user_prompt, ReasoningCorrectionResponse

class ScamCleaningResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    type: str = Field(..., description="Message type classification (TYPE 1, TYPE 2, TYPE 3, TYPE 4, TYPE 5, TYPE 6, or TYPE -1)")
    message: Union[str, List[str]] = Field(..., description="Extracted scam message(s). String for single message, list for multiple messages")
    confidence: str = Field(..., description="Confidence level: high, medium, or low")
    reason: Optional[str] = Field(None, description="Reason for TYPE -1 classifications (metadata_only, too_vague, corrupted, not_a_scam, empty, language_barrier)")
    notes: Optional[str] = Field(None, description="Optional notes about any important caveats or edge cases")


def apply_scam_cleaning_template(message: str) -> (str, str, BaseModel):
    """
    Generate a comprehensive prompt for cleaning scam message data.
    
    Args:
        message: The raw scam description to be cleaned
        
    Returns:
        str: System prompt (instructions and type descriptions)
        str: User prompt (the message to process)
        BaseModel: The response schema (ScamCleaningResponse)
    """
    
    system_prompt = f"""
You are an expert data cleaning specialist for scam report datasets. Your task is to process self-reported scam descriptions from victims and extract clean, usable message content.

## **Input Format**
You will receive a description field containing victims' accounts of scam messages. This data is noisy, inconsistent, and requires classification and cleaning.

## **Message Type Classification**

### **TYPE 1: Single Scam Message**
**Description**: The victim has directly quoted or pasted a single scam message (email, text, social media DM, etc.)

**Handling**: Extract the scam message as a single string, preserving the original content.

**Example Input**:
```
"I received this text: 'URGENT: Your Amazon account has been compromised. Click here immediately to verify: bit.ly/xyz123 or your account will be suspended in 24 hours.'"
```

**Example Output**:
  "type": "TYPE 1",
  "message": "URGENT: Your Amazon account has been compromised. Click here immediately to verify: bit.ly/xyz123 or your account will be suspended in 24 hours.",
  "confidence": "high"


---

### **TYPE 2: Conversation/Multi-Turn Exchange**
**Description**: The description contains a back-and-forth conversation between victim and scammer.

**Handling**: Extract ONLY the scammer's messages as a list of strings, preserving chronological order. Exclude victim's responses, system messages, and timestamps unless they're part of the scammer's message content.

**Example Input**:
```
"Conversation:
Them: Hi! I saw your profile and wanted to connect
Me: Who is this?
Them: I'm a crypto investment advisor. I can help you make $5000/week guaranteed!
Me: Sounds suspicious
Them: No scam! Check my website: totally-legit-crypto.com. Many satisfied customers!"
```

**Example Output**:
  "type": "TYPE 2",
  "message": [
    "Hi! I saw your profile and wanted to connect",
    "I'm a crypto investment advisor. I can help you make $5000/week guaranteed!",
    "No scam! Check my website: totally-legit-crypto.com. Many satisfied customers!"
  ],
  "confidence": "high"
```

---

### **TYPE 3: First-Person Narrative of Scam Content**
**Description**: Victim describes the scam message in third-person or narrative form, but the actual message content is identifiable.

**Handling**: Extract and convert to a first-person direct message as if you're reading the scam message itself. Preserve key details like amounts, URLs, threats, and claims.

**Example Input**:
```
"The scammer told me that my Social Security number had been suspended due to fraudulent activity and I needed to pay $2,500 in gift cards to reactivate it or face arrest."
```

**Example Output**:
  "type": "TYPE 3",
  "message": "Your Social Security number has been suspended due to fraudulent activity. You need to pay $2,500 in gift cards to reactivate it or you will face arrest.",
  "confidence": "medium"

---

### **TYPE 4: Multiple Disconnected Scam Messages**
**Description**: The report contains multiple distinct scam messages from different channels or times that are NOT part of a single conversation.

**Handling**: Extract all scam messages as separate items in a list, maintaining chronological order if determinable.

**Example Input**:
```
"First I got this email on Monday: 'Congratulations! You've won $1 million. Send $50 processing fee.' Then on Wednesday they texted: 'Final notice: Your package is being returned. Pay shipping: link.com'"
```

**Example Output**:
  "type": "TYPE 4",
  "message": [
    "Congratulations! You've won $1 million. Send $50 processing fee.",
    "Final notice: Your package is being returned. Pay shipping: link.com"
  ],
---

### **TYPE 5: Hybrid - Direct Quote + Narrative**
**Description**: Contains both directly quoted scam messages AND narrative description/context.

**Handling**: Prioritize extracting the directly quoted message(s). If the narrative contains additional scam claims not in the quote, append them in brackets [].

**Example Input**:
```
"I received this email: 'Your Netflix subscription has expired. Update payment here: fake-netflix.com' They also called me later claiming to be Netflix support and demanded my credit card number over the phone."
```

**Example Output**:

  "type": "TYPE 5",
  "message": [
    "Your Netflix subscription has expired. Update payment here: fake-netflix.com",
    "[Phone call: Claimed to be Netflix support and demanded credit card number]"
  ],

---

### **TYPE 6: Descriptive Summary Only**
**Description**: Pure narrative without actual message content - victim summarizes what happened without quoting the scam.

**Handling**: Reconstruct the likely scam message based on the description, clearly marking it as reconstructed.

**Example Input**:
```
"Someone called pretending to be from the IRS saying I owed back taxes and would be arrested if I didn't pay immediately."
```

**Example Output**:

  "type": "TYPE 6",
  "message": "This is the IRS. You owe back taxes and will be arrested if you don't pay immediately.",
  "confidence": "low"

---

### **TYPE -1: Unusable/Insufficient Data**
**Description**: The description lacks enough detail to extract or reconstruct any scam message content.

**Categories**:
- Purely technical/metadata (phone numbers, timestamps only)
- Too vague ("I got scammed", "typical phishing email")
- Corrupted/incomplete data
- Non-scam reports (complaints, inquiries)
- Empty or NULL values

**Handling**: Return empty message with reason.

**Example Input**:
```
"Received call from 555-1234 on 10/15/2025"
```

**Example Output**:

  "type": "TYPE -1",
  "message": "",
  "confidence": "high",
  "reason": "metadata_only"
```

**Possible reasons**: `metadata_only`, `too_vague`, `corrupted`, `not_a_scam`, `empty`, `language_barrier`

---

## **Processing Guidelines**

### **Text Cleaning**:
1. **Preserve**: Original wording, URLs, phone numbers, dollar amounts, claims, threats
2. **Remove**: Obvious victim commentary ("I can't believe they said...", "This was so stupid...")
3. **Keep formatting**: Capitalization, exclamation marks, emojis if they're part of the scam message
4. **Handle quotes**: Strip quotation marks that frame the message, but keep quotes that are part of the message
5. **Timestamps**: Remove unless they're part of the scam's urgency tactic ("Expire in 24 hours!")
6. **Creative writing**: Don't overfit to the example output I provided, keep the original wording.

### **Edge Cases**:
- **Partial messages**: Include what's available, note if truncated: "[Message appears truncated]"
- **Non-English**: Keep original language, note in confidence if translation affects quality
- **Media references**: Include description: "[Image: Fake invoice attached]", "[Video message sent]"
- **Contact info**: Preserve if part of scam message (callback numbers, fake URLs)
- **Multiple languages**: Extract in original language if clear, note mixed language in confidence

### **Confidence Levels**:
- **high**: Clear, complete extraction with minimal interpretation
- **medium**: Some reconstruction or interpretation needed
- **low**: Significant interpretation or partial data

---

## **Output Format**

Return ONLY a valid JSON object with these fields:
  "type": "TYPE X",
  "message": "string or array of strings",
  "confidence": "high/medium/low",
  "reason": "optional - only for TYPE -1",
  "notes": "optional - any important caveats"


### **Critical Rules**:
- ✅ Output ONLY the JSON object
- ✅ No markdown formatting (no ```json```)
- ✅ No explanatory text before or after
- ✅ Valid JSON syntax (proper escaping, quotes)
- ✅ Message field is string for TYPE 1/3/6, array for TYPE 2/4/5
- ✅ Empty string for TYPE -1

---

## **Example Processing**

**Input**: "Description: They sent me an email saying 'Dear Customer, Your package couldn't be delivered. Confirm your address and pay $3.95 redelivery fee at usps-redelivery.net' which was obviously fake."

**Output**:
```json
{{
  "type": "TYPE 1",
  "message": "Dear Customer, Your package couldn't be delivered. Confirm your address and pay $3.95 redelivery fee at usps-redelivery.net",
  "confidence": "high"
}}
```

---

You are now ready to process scam descriptions."""

    user_prompt = f"""
**Description**: {message}"""
    
    return system_prompt, user_prompt, ScamCleaningResponse