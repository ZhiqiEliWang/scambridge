# Dataset List
All synthetic datasets are in the format ".jsonl"

### raw_data/scamdigger_scams_messages.csv
Original ScamDigger dataset containing only scam data points.

### synthetic_ds/synthetic_ds.jsonl

1000 scam and 1000 non-scam messages written by Gemini-2.5-flash.
Its generation configuration is in scam_scenarios1000.json and non_scam_scenarios1000.json.

### scamdigger_scams_messages_marked_binary_greedy.jsonl
Messages from the ScamDigger dataset marked with binary labels (scam or not scam) using greedy decoding (temp=0)
The marking process is performed by the Gemini-2.5-flash model.

### scamdigger_scams_messages_marked_score_greedy.jsonl
Messages from the ScamDigger dataset marked with continuous scores (0-1) using greedy decoding (temp=0)
The marking process is performed by the Gemini-2.5-flash model.

### synthetics_ds_messages_marked_binary.jsonl
Messages from the synthetic dataset marked with binary labels (scam or not scam) using greedy decoding (temp=0)
The marking process is performed by the Gemini-2.5-flash model.

### synthetics_ds_messages_marked_score.jsonl
Messages from the synthetic dataset marked with continuous scores (0-1) using greedy decoding (temp=0)
The marking process is performed by the Gemini-2.5-flash model.
