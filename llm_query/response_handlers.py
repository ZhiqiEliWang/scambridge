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
    """
    # Use Pydantic model to validate the response
    try:
        validated_response = response_schema.model_validate_json(response)
        return validated_response.dict()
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