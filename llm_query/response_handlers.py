"""
Response handlers for parsing LLM responses into JSON with retry logic.
"""
import json
import re
from pydantic import BaseModel, ValidationError


def parse_response(response):
    """
    Parse a response string as JSON with retry logic.
    
    Args:
        response: Raw response string from LLM
    
    Returns:
        tuple: (success, parsed_json) where success is bool and parsed_json is dict/None
    """
    
    # Try to parse only once
    cleaned_response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
    try:
        json_response = json.loads(cleaned_response)
        return True, json_response
    except json.JSONDecodeError:
        print(f"Failed to parse JSON from response: {cleaned_response}")
        return False, None


def handle_marking_response(response, markers):
    """
    Handle and validate marking response from LLM.
    
    Args:
        response: Raw response string from LLM
        markers: Dictionary of markers (for validation)
    
    Returns:
        dict: Parsed JSON response or error dict
    """
    success, json_response = parse_response(response)
    
    if success:
        # Validate that all markers are present in response
        return json_response
    else:
        return {
            "error": "Failed to parse JSON",
            "last_raw_response": response
        }


def handle_scam_to_ham_response(response):
    """
    Handle and validate scam-to-ham conversion response from LLM.
    
    Args:
        response: Raw response string from LLM
    
    Returns:
        dict: Parsed JSON response or error dict
    """
    success, json_response = parse_response(response)
    
    if success:
        # Validate that "message" key exists
        if "message" in json_response:
            return json_response
        else:
            return {
                "error": "Response missing 'message' field",
                "last_raw_response": response
            }
    else:
        return {
            "error": "Failed to parse JSON",
            "last_raw_response": response
        }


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
        # Check if keys use spaces (raw LLM output format)
        feature_keys = list(json_data["features"].keys())
        if feature_keys and " " in feature_keys[0]:
            # Convert space-style keys to Features object, then back to underscore-style dict
            features_obj = Features.from_dict(json_data["features"])
            json_data["features"] = features_obj.model_dump()
    
    # Now validate with Pydantic using the converted data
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

def handle_scam_classification_response(response_schema, response):
    """
    Handle and validate scam classification response from LLM.
    """
    return handle_response_with_pydantic(response_schema, response)

def handle_scam_cleaning_response(response_schema, response):
    """
    Handle and validate scam cleaning response from LLM.
    """
    return handle_response_with_pydantic(response_schema, response)

def handle_reasoning_correction_response(response_schema, response):
    """
    Handle and validate reasoning correction response from LLM.
    """
    return handle_response_with_pydantic(response_schema, response)