DATASETS = {
    # scam digger (https://github.com/Betawolf/scamdiggerprofiles)
    "scamdigger": {
        "path": "data/real_world_data/scamdigger_scams_messages.csv",
        "type": "HUMAN_DATASETS",
        "composition": "scam_only"
    },
    # fake job posting (https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
    "fake_job_posting": {
        "path": "data/real_world_data/fake_job_postings.csv",
        "type": "HUMAN_DATASETS",
        "composition": "scam_ham"
    },
    # psyscam (https://arxiv.org/abs/2505.15017)
    "psyscam": {
        "path": "data/hybrid_data/psy_scam_d2.jsonl",
        "type": "HUMAN_DATASETS",
        "composition": "scam_only"
    },
    # swipestats (https://www.swipestats.io/)
    "swipestats_english": {
        "path": "data/real_world_data/swipestats_extracted/swipestats_messages_convo.jsonl",
        "type": "HUMAN_DATASETS",
        "composition": "ham_only"
    },
    "romance_scams": {
        "path": "N/A", # this is a combination of scamdigger and swipestats_english
        "type": "HUMAN_DATASETS",
        "composition": "scam_ham"
    },
    # SMS spam collection UCI (https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
    "sms spam collection UCI": {
        "path": "data/real_world_data/SMSSpamCollection.csv",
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
    # Fraud-R1 (https://huggingface.co/datasets/Chouoftears/Fraud-R1-LLM-Defense-Fraud-Benchmark)
    "fraud-r1": {
        "path": "data/llm_data/FP-base-English.json",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_only"
    },
    # Fraud-R1-level up (https://huggingface.co/datasets/Chouoftears/Fraud-R1-LLM-Defense-Fraud-Benchmark)
    "fraud-r1-level-up": {
        "path": "data/llm_data/FP-levelup-English.json",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_only"
    },
    # BBB filtered dataset
    "bbb_unseen_reconstructed": {
        "path": "data/bbb_data/bbb_unseen_reconstructed/bbb_unseen_reconstructed.jsonl",
        "type": "SYNTHETIC_DATASETS",
        "composition": "scam_only"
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
}