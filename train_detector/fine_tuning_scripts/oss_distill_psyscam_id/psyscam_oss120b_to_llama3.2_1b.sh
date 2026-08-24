#!/bin/bash

# upload_all_models.sh
# Script to upload all fine-tuned models to HuggingFace

HF_USERNAME="ZhiqiEliWang"
BASE_DIR="/data/ollama_ft_models"
LOG_FILE="upload_log_$(date +%Y%m%d_%H%M%S).txt"

# Color codes for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to log messages
log_message() {
    echo -e "$1" | tee -a "$LOG_FILE"
}

# Function to upload a single model
upload_model() {
    local model_dir=$1
    local model_name=$(basename "$model_dir")
    local repo_name="$HF_USERNAME/$model_name"
    
    log_message "${YELLOW}[$(date +%H:%M:%S)]${NC} Starting upload: $model_name"
    
    if hf upload "$repo_name" "$model_dir" --repo-type model; then
        log_message "${GREEN}[$(date +%H:%M:%S)]${NC} ✓ Successfully uploaded: $model_name"
        log_message "    URL: https://huggingface.co/$repo_name"
        return 0
    else
        log_message "${RED}[$(date +%H:%M:%S)]${NC} ✗ Failed to upload: $model_name"
        return 1
    fi
}

# Main execution
log_message "========================================="
log_message "Starting batch upload at $(date)"
log_message "========================================="

# Counter for statistics
total=0
success=0
failed=0

# Get all model directories
for model_dir in "$BASE_DIR"/*/; do
    # Skip if not a directory
    [ -d "$model_dir" ] || continue
    
    model_name=$(basename "$model_dir")
    
    # Skip if it doesn't look like a model directory (check for config.json)
    if [ ! -f "$model_dir/config.json" ]; then
        log_message "${YELLOW}Skipping $model_name (no config.json found)${NC}"
        continue
    fi
    
    total=$((total + 1))
    
    if upload_model "$model_dir"; then
        success=$((success + 1))
    else
        failed=$((failed + 1))
    fi
    
    log_message ""
done

# Summary
log_message "========================================="
log_message "Upload Summary"
log_message "========================================="
log_message "Total models: $total"
log_message "${GREEN}Successfully uploaded: $success${NC}"
log_message "${RED}Failed: $failed${NC}"
log_message "Log file: $LOG_FILE"
log_message "========================================="