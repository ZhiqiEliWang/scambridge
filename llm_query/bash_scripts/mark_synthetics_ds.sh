python llm_query/llm_query_backbone.py \
    --config-name=marking \
    --markers_file llm_query/scam_markers.json \
    --raw_data_directory data/llm_data/synthetic_ds/synthetics_ds.jsonl \
    --llm gemini-2.5-flash \
    --output_directory results \
    --output_file synthetics_ds_messages_marked_score.jsonl \
    --gt \
    # --test \
    # --verbose