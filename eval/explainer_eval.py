import argparse
import json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explainer_model", type=str, required=True)
    parser.add_argument("--detector_output", type=str, required=True)
    parser.add_argument("--good_answer_file", type=str, default="user_study/scam_ham_200_explanations_gpt-5.jsonl")
    args = parser.parse_args()