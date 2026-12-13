"""
Response handlers for parsing LLM responses into JSON.
"""
import json
import re
from pydantic import BaseModel, ValidationError


def parse_response(response):
    """Parse a response string as JSON; returns (success, parsed dict or None)."""
    cleaned_response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
    try:
        json_response = json.loads(cleaned_response)
        return True, json_response
    except json.JSONDecodeError:
        print(f"Failed to parse JSON from response: {cleaned_response}")
        return False, None


def handle_response_with_pydantic(response_schema, response):
    """
    Handle and validate response from LLM with pydantic model.
    Handles both space-style keys (from raw LLM output) and underscore-style keys.
    """
    from llm_query.templates import Features
    
    # First, parse JSON manually to handle space-style feature keys
    success, json_data = parse_response(response)
    if not success:
        return {
            "error": "Failed to parse JSON",
            "last_raw_response": response
        }
    
    # If features field exists with space-style keys, convert using Features.from_dict()
    if "features" in json_data and isinstance(json_data["features"], dict):
        feature_keys = list(json_data["features"].keys())
        if feature_keys and " " in feature_keys[0]:
            # Convert space-style keys to Features object, then back to underscore-style dict
            features_obj = Features.from_dict(json_data["features"])
            json_data["features"] = features_obj.model_dump()
    
    try:
        validated_response = response_schema.model_validate(json_data)
        result = validated_response.model_dump()
        # Convert Features object to dict with original PT names (spaces instead of underscores)
        if hasattr(validated_response, 'features') and hasattr(validated_response.features, 'to_dict'):
            result['features'] = validated_response.features.to_dict()
        return result
    except ValidationError as e:
        return {
            "error": f"Validation failed: {str(e)}",
            "last_raw_response": response
        }
