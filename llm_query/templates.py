"""Scam-to-ham prompt, the PT descriptions, and the detector answer schemas."""
from typing import Dict

from pydantic import BaseModel, ConfigDict, Field


def apply_scam_to_ham_template(scam_message):
    """Prompt for rewriting a scam message into a legitimate (ham) one."""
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


class ScamClassificationSimple(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    scam: int = Field(..., ge=0, le=1, description="1 if message is a scam, 0 if not")
