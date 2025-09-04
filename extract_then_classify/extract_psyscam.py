import argparse
import json
from extract_then_classify.extractors import EmbeddingExtractor
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List
import pandas as pd
from pathlib import Path
from llm_query.utils import mkdir_p


def extract_psyscam_features(text, features, model_name="Qwen/Qwen3-Embedding-0.6B", chunk_size=32, aggregation="max"):
    extractor = EmbeddingExtractor(text, model_name, chunk_size)
    return extractor.extract_features(features, aggregation)

def read_psyscam(file_path):
    features = []
    messages = []
    feature_gt = []
    scams_idx = set()
    with open(file_path, "r") as f:
        for line in f:
            line_dict = json.loads(line)
            features = list(line_dict["features"].keys())
            break
    
    with open(file_path, "r") as f:
        for line in f:
            line_dict = json.loads(line)
            if "message" not in line_dict: # skip irrelevant lines
                continue
            messages.append(line_dict["message"])
            scams_idx.add(line_dict["id"])
            feature_gt.append(line_dict["features"])

    return features, messages, scams_idx, feature_gt


def plot_distribution(feature_list:List[str], all_feature_score:List[List[float]], scams_idx, feature_gt, save_dir):
    feature_label_df = []
    feature_score_df = []
    ground_truth_df = []

    for i, sample_scores in enumerate(all_feature_score): # each message
        if i not in scams_idx:
            continue # skip non-scam messages (as only the scam part of PsyScam has ground truth)
        feature_label_df.append(feature_list[i])
        for j, s in enumerate(sample_scores): # each feature's score in a message
            feature_score_df.append(s)
            ground_truth_df.append(feature_list[j] in feature_gt) # whether the j-th feature is in the ground truth

    df = pd.DataFrame({
        "feature": feature_label_df,
        "score": feature_score_df,
        "ground_truth": ground_truth_df
    })

    for feature in feature_list:
        feature_data = df[df["feature"] == feature]
        plt.figure(figsize=(12, 6))
        sns.boxplot(x="ground_truth", y="score", data=feature_data, hue="ground_truth")
        plt.title(f"Feature Score Distribution for {feature}")
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{feature}_distribution.pdf", bbox_inches="tight")
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Extract Psyscam features")
    parser.add_argument("--psyscam_path", type=str, default="data/llm_data/synthetic_ds/psy_scam_hybrid.jsonl", help="Path to the psyscam file")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-Embedding-0.6B", help="Model name")
    parser.add_argument("--chunk_size", type=int, default=32, help="Chunk size")
    parser.add_argument("--output_path", type=str, default="results/psyscam_toy_example", help="Output path for feature scores")
    parser.add_argument("--aggregation", type=str, default="max", help="Aggregation method")

    args = parser.parse_args()

    feature_list, messages, scams_idx, feature_gt = read_psyscam(args.psyscam_path)

    mkdir_p(args.output_path)

    if not Path(args.output_path + f"/all_feature_scores_{args.aggregation}.pkl").exists():
        all_feature_score = []

        for m in tqdm(messages, desc="Extracting features"):
            feature_score = extract_psyscam_features(m, feature_list, args.model_name, args.chunk_size, args.aggregation)

            all_feature_score.append(feature_score)

        with open(args.output_path + f"/all_feature_scores_{args.aggregation}.pkl", "wb") as f:
            pickle.dump(all_feature_score, f)

    else:
        with open(args.output_path + f"/all_feature_scores_{args.aggregation}.pkl", "rb") as f:
            all_feature_score = pickle.load(f)

    plot_distribution(feature_list, all_feature_score, scams_idx, feature_gt, args.output_path)


if __name__ == "__main__":
    main()