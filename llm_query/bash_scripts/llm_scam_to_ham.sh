python llm_query/llm_scam_to_ham.py \
    --llm gemini-2.5-pro \
    --input_file data/raw_data/psy_scam_d2.jsonl \
    --output_directory data/llm_data/synthetic_ds/ \
    --output_file psy_scam_hybrid.jsonl \
    # --test \
    # --verbose