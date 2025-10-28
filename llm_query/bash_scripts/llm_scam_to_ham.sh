python llm_query/llm_query_backbone.py \
    --config-name=scam_to_ham \
    --llm gemini-2.5-pro \
    --input_file data/real_world_data/psy_scam_d2.jsonl \
    --output_directory data/llm_data/synthetic_ds/ \
    --output_file psy_scam_hybrid.jsonl \
    # --test \
    # --verbose