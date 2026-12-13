import os

WITH_ROMANCE = os.environ.get("SCAMBRIDGE_WITH_ROMANCE") == "1"

DATASETS = {
    # scam digger (https://github.com/Betawolf/scamdiggerprofiles)
    "scamdigger": {
        "path": "data/real_world_data/scamdigger_scams_messages.csv",
        "type": "HUMAN_DATASETS",
        "composition": "scam_only"
    },
    # swipestats (https://www.swipestats.io/)
    "swipestats_english": {
        "path": "data/real_world_data/swipestats_extracted/swipestats_messages_convo.jsonl",
        "type": "HUMAN_DATASETS",
        "composition": "ham_only"
    },
    # combination of scamdigger (scam) and swipestats_english (ham)
    "romance_scams": {
        "path": "data/real_world_data/romance_scams.jsonl",
        "type": "HUMAN_DATASETS",
        "composition": "scam_ham"
    },
    "smishtank": {
        "path": "data/real_world_data/smishtank.csv",
        "type": "HUMAN_DATASETS",
        "composition": "scam_only"
    },
    "psyscam_hybrid": {
        "path": "data/hybrid_data/psyscam_hybrid.jsonl",
        "type": "HYBRID_DATASETS",
        "composition": "scam_ham"
    },
    "clean_psyscam_hybrid": {
        "path": "data/hybrid_data/clean_psyscam_hybrid.jsonl",
        "type": "HYBRID_DATASETS",
        "composition": "scam_ham"
    },
    # from paper "Can You Walk Me Through It? Explainable SMS-Phishing Detection Using LLM-Based Agents"
    # https://github.com/yizhu-joy/SmishX/blob/116a8c827741e0572563f678d25ed04306b1e3ff/data/dataset.csv
    "smish_x_dataset": {
        "path": "data/real_world_data/smish_x_dataset.csv",
        "type": "HUMAN_DATASETS",
        "composition": "scam_ham"
    },
    # ephishllm dataset (https://arxiv.org/abs/2509.01791)
    "ephishllm_english": {
        "path": "data/llm_data/ephishLLM.json",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_ham"
    },
    "ephishllm": {
        "path": "data/llm_data/ephishLLM.json",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_ham"
    },
    # BBB filtered dataset
    "bbb_unseen_reconstructed": {
        "path": "data/bbb_data/bbb_unseen_reconstructed/bbb_unseen_reconstructed.jsonl",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_only"
    }
}
