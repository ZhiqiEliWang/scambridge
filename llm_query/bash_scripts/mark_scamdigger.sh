python llm_query/llm_marking.py \
    --markers_file llm_query/scam_markers.json \
    --raw_data_directory data/real_world_data/scamdigger_scams_messages.csv \
    --llm gemini-2.5-flash \
    --output_directory data/llm_data \
    --output_file scamdigger_scams_messages_marked_score.jsonl \
    # --test \
    # --verbose