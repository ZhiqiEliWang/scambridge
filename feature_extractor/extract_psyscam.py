# case study on feature extractor with psyscam dataset

import argparse
import json
from feature_extractor.extractors import EmbeddingExtractor, ZeroShotClassifier
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple
import pandas as pd
from pathlib import Path
from llm_query.utils import mkdir_p
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, matthews_corrcoef
import numpy as np

sns.set_context("paper")
sns.color_palette("pastel")

feature_description_mapping = {
    "Authority and Impersonation": "Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired",
    "Phantom Riches": "Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71",
    "Fear and Intimidation": "Fear and Intimidation | Fear of loss and penalties | You will be arrested!",
    "Liking": "Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have",
    "Urgency and Scarcity": "Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees",
    "Pretext and Trust": "Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]",
    "Reciprocity": "Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software",
    "Consistency": "Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)",
    "Social Proof": "Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies"
}

feature_example_mapping = {
    "Authority and Impersonation": "Person claimed to be calling for Finance America, claiming our home warranty was expired",
    "Phantom Riches": "Your phone Number was randomly selected from the US database and you have won 18,087.71",
    "Fear and Intimidation": "You will be arrested!",
    "Liking": "I am always available to help, and it’s my pleasure to answer any questions you may have",
    "Urgency and Scarcity": "We are currently in urgent need of 100 employees",
    "Pretext and Trust": "This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]",
    "Reciprocity": "We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software",
    "Consistency": "Starts with small asks (fill a form) and escalate to big asks (invest money)",
    "Social Proof": "Your resume has been recommended by many online recruitment companies"
}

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
            if type(line_dict["message"]) is not str: 
                raise ValueError(f"Message is not a string: \n{line_dict}")
            messages.append(line_dict["message"])
            if line_dict["scam"] == 1: 
                scams_idx.add(line_dict["id"]-1) # file id starts from 1, convert to index starting from 0
            feature_gt.append(line_dict["features"])
    return features, messages, scams_idx, feature_gt


def plot_distribution(feature_list:List[str], all_feature_score:List[List[float]], scams_idx, feature_gt, save_dir):
    feature_label_scam_df = []
    feature_score_scam_df = []
    ground_truth_scam_df = []
    feature_label_non_scam_df = []
    feature_score_non_scam_df = []

    for i, sample_scores in enumerate(all_feature_score): # each message
        if i not in scams_idx:
            for j, s in enumerate(sample_scores): # each feature's score in a message
                feature_score_non_scam_df.append(s)
                feature_label_non_scam_df.append(feature_list[j])
        else:
            for j, s in enumerate(sample_scores): # each feature's score in a message
                feature_score_scam_df.append(s)
                feature_label_scam_df.append(feature_list[j])
                ground_truth_scam_df.append(feature_gt[i][feature_list[j]]) # whether the j-th feature is in the ground truth

    df_scam = pd.DataFrame({
        "feature": feature_label_scam_df,
        "score": feature_score_scam_df,
        "ground_truth": ground_truth_scam_df
    })
    df_non_scam = pd.DataFrame({
        "feature": feature_label_non_scam_df,
        "score": feature_score_non_scam_df
    })

    for feature in feature_list:
        # plot histogram with sns
        plt.figure(figsize=(12, 6))
        feature_df = df_scam[df_scam["feature"] == feature]
        sns.histplot(
            data=feature_df, 
            x="score", 
            hue="ground_truth",
            bins=30, 
            kde=True,
            palette={True: "green", False: "red"}, 
            alpha=0.6,  # Add some transparency to see overlapping areas
            multiple="layer"  # Layer the histograms instead of stacking them
        )
        plt.title(f"Feature Score Distribution for {feature}")
        plt.xlabel("Score")
        plt.ylabel("Frequency")
        plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{feature}_distribution.pdf", bbox_inches="tight")
        plt.close()

    # one plot for all features
    plt.figure(figsize=(16, 10))
    sns.histplot(
        data=df_scam, 
        x="score", 
        hue="ground_truth",
        bins=30, 
        palette={True: "green", False: "red"}, 
        alpha=0.6,  # Add some transparency to see overlapping areas
        multiple="stack"  # Stack the histograms
    )
    plt.title(f"Feature Score Distribution for All Features")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_features_distribution.pdf", bbox_inches="tight")
    plt.close()

    # calculate ROC AUC, and accuracy for each feature
    roc_auc_list = []
    accuracy_list = []
    for feature in feature_list:
        feature_df = df_scam[df_scam["feature"] == feature]
        y_true = feature_df["ground_truth"]
        y_scores = feature_df["score"]
        
        # Calculate ROC AUC
        roc_auc = roc_auc_score(y_true, y_scores)
        roc_auc_list.append((feature, roc_auc))
        
        # Find threshold that maximizes MCC
        # Create array of possible thresholds to test
        unique_scores = np.sort(np.unique(y_scores))
        # Add midpoints between scores as potential thresholds
        thresholds = np.concatenate([
            [unique_scores[0] - 0.1],  # Add threshold below minimum
            (unique_scores[:-1] + unique_scores[1:]) / 2,  # Midpoints
            [unique_scores[-1] + 0.1]  # Add threshold above maximum
        ])
        
        # Calculate MCC for each threshold
        mcc_scores = []
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            mcc = matthews_corrcoef(y_true, y_pred)
            mcc_scores.append(mcc)
        
        # Find threshold with highest MCC
        best_threshold_idx = np.argmax(mcc_scores)
        best_threshold = thresholds[best_threshold_idx]
        max_mcc = mcc_scores[best_threshold_idx]
        
        # Calculate metrics at best threshold
        y_pred = (y_scores >= best_threshold).astype(int)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
        
        # Calculate AUPRC
        auprc = average_precision_score(y_true, y_scores)
        
        print(f"Feature: {feature}")
        print(f"  ROC AUC: {roc_auc:.4f}, AUPRC: {auprc:.4f}")
        print(f"  At threshold {best_threshold:.4f} (max MCC: {max_mcc:.4f}): Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, MCC: {mcc:.4f}")

    # now, plot the distribution of feature scores wrt it being a scam or not
    # merge df_scam and df_non_scam
    df_scam["scam"] = 1
    df_non_scam["scam"] = 0
    df_all = pd.concat([df_scam[["feature", "score", "scam"]], df_non_scam[["feature", "score", "scam"]]], ignore_index=True)
    plt.figure(figsize=(16, 10))
    sns.histplot(
        data=df_all, 
        x="score", 
        hue="scam",
        bins=30, 
        alpha=0.6,  # Add some transparency to see overlapping areas
        multiple="stack"  # Stack the histograms
    )
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_features_distribution_scam_non_scam.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {save_dir}/all_features_distribution_scam_non_scam.pdf")

    # print the correlation between feature and scam label
    print("Feature correlation with scam label:")
    for feature in feature_list:
        feature_df = df_all[df_all["feature"] == feature]
        correlation = feature_df["score"].corr(feature_df["scam"])
        print(f"  {feature}: {correlation:.4f}")

import json
import pickle
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from llm_query.utils import mkdir_p
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm
import hydra
from omegaconf import DictConfig

from feature_extractor.extractors import EmbeddingExtractor, ZeroShotClassifier

sns.set_context("paper")
sns.color_palette("pastel")

feature_description_mapping = {
    "Authority and Impersonation": "Authority and Impersonation | Tend to obey authorities and credible individuals | Person claimed to be calling for Finance America, claiming our home warranty was expired",
    "Phantom Riches": "Phantom Riches | Visceral triggers of desire that override rationality | Your phone Number was randomly selected from the US database and you have won 18,087.71",
    "Fear and Intimidation": "Fear and Intimidation | Fear of loss and penalties | You will be arrested!",
    "Liking": "Liking | Preference for saying “yes” to people they like | I am always available to help, and it’s my pleasure to answer any questions you may have",
    "Urgency and Scarcity": "Urgency and Scarcity | Sense of urgency and scarcity assign more value to items | We are currently in urgent need of 100 employees",
    "Pretext and Trust": "Pretext and Trust | Tendency to trust credible individuals | This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]",
    "Reciprocity": "Reciprocity | Tendency to feel obliged to repay favors from others | We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software",
    "Consistency": "Consistency | Tendency to behave consistently with past behaviors | Starts with small asks (fill a form) and escalate to big asks (invest money)",
    "Social Proof": "Social Proof | Tendency to refer majority’s behavior to guide own actions | Your resume has been recommended by many online recruitment companies"
}

feature_example_mapping = {
    "Authority and Impersonation": "Person claimed to be calling for Finance America, claiming our home warranty was expired",
    "Phantom Riches": "Your phone Number was randomly selected from the US database and you have won 18,087.71",
    "Fear and Intimidation": "You will be arrested!",
    "Liking": "I am always available to help, and it’s my pleasure to answer any questions you may have",
    "Urgency and Scarcity": "We are currently in urgent need of 100 employees",
    "Pretext and Trust": "This is an urgent message for [MY NAME]. I’m calling regarding a complaint scheduled to be filed out of [Our County Name]",
    "Reciprocity": "We will send you a check to purchase equipment such as new apple laptop and iphone 14 and software",
    "Consistency": "Starts with small asks (fill a form) and escalate to big asks (invest money)",
    "Social Proof": "Your resume has been recommended by many online recruitment companies"
}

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
            if type(line_dict["message"]) is not str: 
                raise ValueError(f"Message is not a string: 
{line_dict}")
            messages.append(line_dict["message"])
            if line_dict["scam"] == 1: 
                scams_idx.add(line_dict["id"]-1) # file id starts from 1, convert to index starting from 0
            feature_gt.append(line_dict["features"])
    return features, messages, scams_idx, feature_gt


def plot_distribution(feature_list:List[str], all_feature_score:List[List[float]], scams_idx, feature_gt, save_dir):
    feature_label_scam_df = []
    feature_score_scam_df = []
    ground_truth_scam_df = []
    feature_label_non_scam_df = []
    feature_score_non_scam_df = []

    for i, sample_scores in enumerate(all_feature_score): # each message
        if i not in scams_idx:
            for j, s in enumerate(sample_scores): # each feature's score in a message
                feature_score_non_scam_df.append(s)
                feature_label_non_scam_df.append(feature_list[j])
        else:
            for j, s in enumerate(sample_scores): # each feature's score in a message
                feature_score_scam_df.append(s)
                feature_label_scam_df.append(feature_list[j])
                ground_truth_scam_df.append(feature_gt[i][feature_list[j]]) # whether the j-th feature is in the ground truth

    df_scam = pd.DataFrame({
        "feature": feature_label_scam_df,
        "score": feature_score_scam_df,
        "ground_truth": ground_truth_scam_df
    })
    df_non_scam = pd.DataFrame({
        "feature": feature_label_non_scam_df,
        "score": feature_score_non_scam_df
    })

    for feature in feature_list:
        # plot histogram with sns
        plt.figure(figsize=(12, 6))
        feature_df = df_scam[df_scam["feature"] == feature]
        sns.histplot(
            data=feature_df, 
            x="score", 
            hue="ground_truth",
            bins=30, 
            kde=True,
            palette={True: "green", False: "red"}, 
            alpha=0.6,  # Add some transparency to see overlapping areas
            multiple="layer"  # Layer the histograms instead of stacking them
        )
        plt.title(f"Feature Score Distribution for {feature}")
        plt.xlabel("Score")
        plt.ylabel("Frequency")
        plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{feature}_distribution.pdf", bbox_inches="tight")
        plt.close()

    # one plot for all features
    plt.figure(figsize=(16, 10))
    sns.histplot(
        data=df_scam, 
        x="score", 
        hue="ground_truth",
        bins=30, 
        palette={True: "green", False: "red"}, 
        alpha=0.6,  # Add some transparency to see overlapping areas
        multiple="stack"  # Stack the histograms
    )
    plt.title(f"Feature Score Distribution for All Features")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_features_distribution.pdf", bbox_inches="tight")
    plt.close()

    # calculate ROC AUC, and accuracy for each feature
    roc_auc_list = []
    accuracy_list = []
    for feature in feature_list:
        feature_df = df_scam[df_scam["feature"] == feature]
        y_true = feature_df["ground_truth"]
        y_scores = feature_df["score"]
        
        # Calculate ROC AUC
        roc_auc = roc_auc_score(y_true, y_scores)
        roc_auc_list.append((feature, roc_auc))
        
        # Find threshold that maximizes MCC
        # Create array of possible thresholds to test
        unique_scores = np.sort(np.unique(y_scores))
        # Add midpoints between scores as potential thresholds
        thresholds = np.concatenate([
            [unique_scores[0] - 0.1],  # Add threshold below minimum
            (unique_scores[:-1] + unique_scores[1:]) / 2,  # Midpoints
            [unique_scores[-1] + 0.1]  # Add threshold above maximum
        ])
        
        # Calculate MCC for each threshold
        mcc_scores = []
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            mcc = matthews_corrcoef(y_true, y_pred)
            mcc_scores.append(mcc)
        
        # Find threshold with highest MCC
        best_threshold_idx = np.argmax(mcc_scores)
        best_threshold = thresholds[best_threshold_idx]
        max_mcc = mcc_scores[best_threshold_idx]
        
        # Calculate metrics at best threshold
        y_pred = (y_scores >= best_threshold).astype(int)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
        
        # Calculate AUPRC
        auprc = average_precision_score(y_true, y_scores)
        
        print(f"Feature: {feature}")
        print(f"  ROC AUC: {roc_auc:.4f}, AUPRC: {auprc:.4f}")
        print(f"  At threshold {best_threshold:.4f} (max MCC: {max_mcc:.4f}): Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, MCC: {mcc:.4f}")

    # now, plot the distribution of feature scores wrt it being a scam or not
    # merge df_scam and df_non_scam
    df_scam["scam"] = 1
    df_non_scam["scam"] = 0
    df_all = pd.concat([df_scam[["feature", "score", "scam"]], df_non_scam[["feature", "score", "scam"]]], ignore_index=True)
    plt.figure(figsize=(16, 10))
    sns.histplot(
        data=df_all, 
        x="score", 
        hue="scam",
        bins=30, 
        alpha=0.6,  # Add some transparency to see overlapping areas
        multiple="stack"  # Stack the histograms
    )
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_features_distribution_scam_non_scam.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {save_dir}/all_features_distribution_scam_non_scam.pdf")

    # print the correlation between feature and scam label
    print("Feature correlation with scam label:")
    for feature in feature_list:
        feature_df = df_all[df_all["feature"] == feature]
        correlation = feature_df["score"].corr(feature_df["scam"])
        print(f"  {feature}: {correlation:.4f}")

def plot_distribution_no_agg(feature_list:List[str], all_feature_score:List[List[Tuple[str, List[float]]]], scams_idx, save_dir):
    """
    plot the distribution of each feature's score 
    """
    sentences = []
    features = []
    scores = []
    scam_labels = []

    for i, sample in enumerate(all_feature_score): # each message
        for sent, sent_scores in sample: # each sentence
            for j, s in enumerate(sent_scores): # each feature's score in a sentence
                sentences.append(sent)
                features.append(feature_list[j])
                scores.append(s)
                scam_labels.append(1 if i in scams_idx else 0)

    df = pd.DataFrame({
        "sentence": sentences,
        "feature": features,
        "score": scores,
        "scam_label": scam_labels
    })
    for feature in feature_list:
        # plot histogram with sns
        plt.figure(figsize=(12, 6))
        feature_df = df[df["feature"] == feature]
        sns.histplot(
            data=feature_df, 
            x="score", 
            hue="scam_label",
            bins=30, 
            kde=True,
            alpha=0.6,  # Add some transparency to see overlapping areas
            multiple="stack"  # Layer the histograms instead of stacking them
        )
        plt.xlabel("Score")
        plt.ylabel("Frequency")
        plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{feature}_distribution_sentence_level.pdf", bbox_inches="tight")
        print(f"Saved {save_dir}/{feature}_distribution_sentence_level.pdf")
        plt.close()

    # all features in one plot
    plt.figure(figsize=(16, 10))
    sns.histplot(
        data=df, 
        x="score", 
        hue="scam_label",
        bins=30, 
        alpha=0.6,  # Add some transparency to see overlapping areas
        multiple="stack"  # Stack the histograms
    )
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.xlim(0, 1)  # Ensure x-axis is always from 0 to 1
    plt.tight_layout()
    plt.savefig(f"{save_dir}/all_features_distribution_sentence_level.pdf", bbox_inches="tight")
    print(f"Saved {save_dir}/all_features_distribution_sentence_level.pdf")
    plt.close()


def find_fp(feature_list:List[str], all_feature_score:List[List[float]], scams_idx, feature_gt, threshold=0.8):
    """
    List the false positive cases where the feature is not in the ground truth but the score is above the threshold
    """
    false_positives = []
    for i, sample_scores in enumerate(all_feature_score): # each message
        if i not in scams_idx:
            continue # skip non-scam messages (as only the scam part of PsyScam has ground truth)
        for j, feature in enumerate(feature_list):
            score = sample_scores[j]
            if feature_gt[i][feature] == 0 and score > threshold:
                false_positives.append((i, feature, score))
    # print the false positives
    for idx, feature, score in false_positives:
        print(f"False positive in message {idx} - Feature: {feature}, Score: {score:.4f}")


@hydra.main(config_path="../config/feature_extractor_exp", config_name="config")
def main(cfg: DictConfig):
    cfg.output_path = cfg.output_path + f"/extractor_{cfg.extractor}"
    if cfg.chunk_size > 0:
        cfg.output_path += f"_chunk_size_{cfg.chunk_size}_agg_{cfg.aggregation}"
    else:
        cfg.output_path += f"_full_text"
    if cfg.feature_description_mapping:
        cfg.output_path += "_with_description"
    if cfg.sentence_partition:
        cfg.output_path += "_sentence_partition"
    if cfg.aggregation is not None:
        cfg.output_path += f"_{cfg.aggregation}"
    if cfg.model_name == "facebook/bart-large-mnli":
        cfg.output_path += "_bart"
    elif "tasksource/deberta-small-long-nli" in cfg.model_name:
        cfg.output_path += "_deberta"
    elif "deberta_nli_ft" in cfg.model_name:
        cfg.output_path += "_deberta_ft"
    elif "bart_nli_ft" in cfg.model_name:
        cfg.output_path += "_bart_ft"
    else:
        raise ValueError(f"Unknown model name: {cfg.model_name}")


    feature_list, messages, scams_idx, feature_gt = read_psyscam(cfg.psyscam_path)
    mkdir_p(cfg.output_path)

    if not Path(cfg.output_path + f"/all_feature_scores.pkl").exists():
        all_feature_score = []
        if cfg.extractor == "embedding":
            feature_extractor = EmbeddingExtractor(cfg.model_name)
        elif cfg.extractor == "classifier":
            feature_extractor = ZeroShotClassifier(cfg.model_name)
        else:
            raise ValueError(f"Unknown extractor type: {cfg.extractor}")

        for m in tqdm(messages, desc="Extracting features"):
            feature_score = feature_extractor.extract_features(
                m, 
                feature_list, 
                cfg.aggregation, 
                cfg.chunk_size, 
                verbose=cfg.verbose,
                feature_description_mapping=feature_description_mapping if cfg.feature_description_mapping else None,
                sentence_partition=cfg.sentence_partition,
            )

            all_feature_score.append(feature_score)

        with open(cfg.output_path + f"/all_feature_scores.pkl", "wb") as f:
            pickle.dump(all_feature_score, f)

    else:
        with open(cfg.output_path + f"/all_feature_scores.pkl", "rb") as f:
            all_feature_score = pickle.load(f)

    if cfg.aggregation is not None:
        plot_distribution(feature_list, all_feature_score, scams_idx, feature_gt, cfg.output_path)
        # find_fp(feature_list, all_feature_score, scams_idx, feature_gt, threshold=0.8)
    else:
        plot_distribution_no_agg(feature_list, all_feature_score, scams_idx, cfg.output_path)


if __name__ == "__main__":
    main()



def find_fp(feature_list:List[str], all_feature_score:List[List[float]], scams_idx, feature_gt, threshold=0.8):
    """
    List the false positive cases where the feature is not in the ground truth but the score is above the threshold
    """
    false_positives = []
    for i, sample_scores in enumerate(all_feature_score): # each message
        if i not in scams_idx:
            continue # skip non-scam messages (as only the scam part of PsyScam has ground truth)
        for j, feature in enumerate(feature_list):
            score = sample_scores[j]
            if feature_gt[i][feature] == 0 and score > threshold:
                false_positives.append((i, feature, score))
    # print the false positives
    for idx, feature, score in false_positives:
        print(f"False positive in message {idx} - Feature: {feature}, Score: {score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Extract Psyscam features")
    parser.add_argument("--psyscam_path", type=str, default="data/llm_data/synthetic_ds/psy_scam_hybrid.jsonl", help="Path to the psyscam file")
    parser.add_argument("--extractor", type=str, default="classifier", help="Extractor type: embedding or classifier")
    parser.add_argument("--model_name", type=str, default="tasksource/deberta-small-long-nli", help="Model name")
    parser.add_argument("--chunk_size", type=int, default=-1, help="Chunk size")
    parser.add_argument("--sentence_partition", action="store_true", help="Use sentence partitioning")
    parser.add_argument("--output_path", type=str, default="results/psyscam_toy_example", help="Output path for feature scores")
    parser.add_argument("--aggregation", type=str, default=None, help="Aggregation method")
    parser.add_argument("--feature_description_mapping", action="store_true", help="Use feature description mapping")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    args.output_path = args.output_path + f"/extractor_{args.extractor}"
    if args.chunk_size > 0:
        args.output_path += f"_chunk_size_{args.chunk_size}_agg_{args.aggregation}"
    else:
        args.output_path += f"_full_text"
    if args.feature_description_mapping:
        args.output_path += "_with_description"
    if args.sentence_partition:
        args.output_path += "_sentence_partition"
    if args.aggregation is not None:
        args.output_path += f"_{args.aggregation}"
    if args.model_name == "facebook/bart-large-mnli":
        args.output_path += "_bart"
    elif "tasksource/deberta-small-long-nli" in args.model_name:
        args.output_path += "_deberta"
    elif "deberta_nli_ft" in args.model_name:
        args.output_path += "_deberta_ft"
    elif "bart_nli_ft" in args.model_name:
        args.output_path += "_bart_ft"
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")


    feature_list, messages, scams_idx, feature_gt = read_psyscam(args.psyscam_path)
    mkdir_p(args.output_path)

    if not Path(args.output_path + f"/all_feature_scores.pkl").exists():
        all_feature_score = []
        if args.extractor == "embedding":
            feature_extractor = EmbeddingExtractor(args.model_name)
        elif args.extractor == "classifier":
            feature_extractor = ZeroShotClassifier(args.model_name)
        else:
            raise ValueError(f"Unknown extractor type: {args.extractor}")

        for m in tqdm(messages, desc="Extracting features"):
            feature_score = feature_extractor.extract_features(
                m, 
                feature_list, 
                args.aggregation, 
                args.chunk_size, 
                verbose=args.verbose,
                feature_description_mapping=feature_description_mapping if args.feature_description_mapping else None,
                sentence_partition=args.sentence_partition,
            )

            all_feature_score.append(feature_score)

        with open(args.output_path + f"/all_feature_scores.pkl", "wb") as f:
            pickle.dump(all_feature_score, f)

    else:
        with open(args.output_path + f"/all_feature_scores.pkl", "rb") as f:
            all_feature_score = pickle.load(f)

    if args.aggregation is not None:
        plot_distribution(feature_list, all_feature_score, scams_idx, feature_gt, args.output_path)
        # find_fp(feature_list, all_feature_score, scams_idx, feature_gt, threshold=0.8)
    else:
        plot_distribution_no_agg(feature_list, all_feature_score, scams_idx, args.output_path)



if __name__ == "__main__":
    main()