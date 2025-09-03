import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from pathlib import Path
import argparse
from llm_query.utils import mkdir_p, title_case_remove_underscores

sns.set_context("paper")
sns.set_palette("husl")

def load_jsonl(file_path, binary=False, load_gt=False):
    """
    input: filename
    output: dict of {
        "id": str,
        {
        "prediction": {"trait_name": int/float},
        "scam": int # only if load_gt=True
        }
    }
    """
    ret_dict = {}
    with open(file_path, 'r') as f:
        for line in f:
            line_json = json.loads(line)
            if "id" in line_json and "annotation" in line_json:
                id = line_json["id"]
                if "error" in line_json["annotation"] or "last_raw_response" in line_json["annotation"]:
                    continue # skip errored ones
                annotations = dict()
                for k, v in line_json["annotation"].items():
                    annotations[k] = v["classification"] if binary else v["score"]
                if load_gt and "scam" in line_json:
                    ret_dict[id] = {"prediction": annotations, "scam": line_json["scam"]}
                else:
                    ret_dict[id] = {"prediction": annotations}
    return ret_dict


def read_scam_digger(scam_digger_binary_dir, scam_digger_greedy_dir):
    binary_data = load_jsonl(scam_digger_binary_dir, binary=True, load_gt=False)
    score_data = load_jsonl(scam_digger_greedy_dir, binary=False, load_gt=False)

    ids = list(set(binary_data.keys()) & set(score_data.keys()))
    traits = list(binary_data[ids[0]]["prediction"].keys())

    # prepare for dataframe
    id_list = []
    binary_pred_list = []
    score_list = []
    trait_list = []

    for id in ids:
        for trait in traits:
            id_list.append(id)
            binary_pred_list.append(binary_data[id]["prediction"][trait])
            score_list.append(score_data[id]["prediction"][trait])
            trait_list.append(trait)

    df = pd.DataFrame({
        "id": id_list,
        "trait": trait_list,
        "binary_prediction": binary_pred_list,
        "score": score_list
    })
    return df, traits


def read_synthetics_ds(synthetics_score_dir, synthetics_binary_dir, synthetics_scam_scenario_dir):
    """
    Read files related to analyzing synthetics dataset marking
    
    Returned values:
    1. a dataframe of ground-truth traits used to generate (in scenario files) messages
      and its corresponding scores and binary predictions made by llm

    2. a dataframe of scores and binary predictions for each message in the synthetic dataset
      (similar to the output of read_scam_digger)
    """

    # Task 1:
    def read_scam_scenarios(file_path):
        ret = []
        with open(file_path, 'r') as f:
            scenarios = json.load(f)
            for scenario in scenarios:
                ret.append(list(scenario["markers"].keys()))
        return ret

    score_data = load_jsonl(synthetics_score_dir, binary=False, load_gt=True)
    binary_data = load_jsonl(synthetics_binary_dir, binary=True, load_gt=True)

    traits_gt_list = read_scam_scenarios(synthetics_scam_scenario_dir)

    # get the common keys of scams:
    score_ids = set([k for k, v in score_data.items() if v["scam"] == 1])
    binary_ids = set([k for k, v in binary_data.items() if v["scam"] == 1])
    common_ids = sorted(list(score_ids & binary_ids))

    traits = list(binary_data[common_ids[0]]["prediction"].keys())

    # building the df
    traits_gt_vs_score_df_dict = {
        "id": [],
        "trait": [],
        "trait_gt": [],
        "binary_prediction": [],
        "score": [],
    }

    for id in common_ids:
        # get traits ground truth from the scenario
        traits_gt = traits_gt_list[id]
        for trait in traits:
            traits_gt_vs_score_df_dict["trait"].append(trait)
            traits_gt_vs_score_df_dict["id"].append(id)
            traits_gt_vs_score_df_dict["trait_gt"].append(1 if trait in traits_gt else 0)
            traits_gt_vs_score_df_dict["binary_prediction"].append(binary_data[id]["prediction"][trait])
            traits_gt_vs_score_df_dict["score"].append(score_data[id]["prediction"][trait])
    traits_gt_vs_score_df = pd.DataFrame(traits_gt_vs_score_df_dict)

    # task 2

    trait_binary_vs_score_df_dict = {
        "id": [],
        "trait": [],
        "binary_prediction": [],
        "score": [],
    }

    for id in common_ids:
        for trait in traits:
            trait_binary_vs_score_df_dict["id"].append(id)
            trait_binary_vs_score_df_dict["trait"].append(trait)
            trait_binary_vs_score_df_dict["binary_prediction"].append(binary_data[id]["prediction"][trait])
            trait_binary_vs_score_df_dict["score"].append(score_data[id]["prediction"][trait])
    trait_binary_vs_score_df = pd.DataFrame(trait_binary_vs_score_df_dict)

    return traits_gt_vs_score_df, trait_binary_vs_score_df, traits


def score_distributions(data: pd.DataFrame, traits: list, output_dir, scam_only=False):
    for trait in traits:
        plt.figure(figsize=(8, 6))
        subset = data[data['trait'] == trait]
        sns.histplot(subset, x="score", bins=20, kde=True)
        
        title = title_case_remove_underscores(trait)
        plt.title(f"Distribution of {title} Scores")
        plt.xlabel(f"{title} Score")
        plt.ylabel("Frequency")
        sns.despine()
        
        plt.savefig(f"{output_dir}/score_distribution_{trait}.pdf", bbox_inches='tight')
        print(f"Saved score distribution for {trait} at {output_dir}/score_distribution_{trait}.pdf")
        plt.close()
        
    # combined plot
    plt.figure(figsize=(12, 8))
    ax = sns.histplot(data, x="score", hue="trait", bins=20, kde=True, element="step", stat="density", common_norm=False)
    
    plt.title("Distribution of Scores Across All Traits")
    plt.xlabel("Score")
    plt.ylabel("Density")
    sns.despine()
    
    # Get the current legend and update its labels
    leg = ax.get_legend()
    leg.set_title("Trait")
    for text, trait in zip(leg.get_texts(), traits):
        text.set_text(title_case_remove_underscores(trait))
        
    plt.savefig(f"{output_dir}/score_distribution_all_traits.pdf", bbox_inches='tight')
    print(f"Saved combined score distribution at {output_dir}/score_distribution_all_traits.pdf")
    plt.close()


def gt_llm_annotation_comparison(traits_gt_vs_score_df, traits, output_dir):
    """
    1. plot distribution of distance between the score prediction and the ground truth
    2. compute the accuracy of binary prediction for each trait
    """
    # Task 2: compute accuracy
    accuracy_results = {}
    for trait in traits:
        subset_df = traits_gt_vs_score_df[traits_gt_vs_score_df['trait'] == trait]
        correct_predictions = (subset_df['trait_gt'] == subset_df['binary_prediction']).sum()
        total_predictions = len(subset_df)
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        accuracy_results[trait] = accuracy

    print("--- Binary Prediction Accuracy vs. Ground Truth ---")
    for trait, acc in accuracy_results.items():
        print(f"{title_case_remove_underscores(trait)}: {acc:.2%}")
    print("----------------------------------------------------")

    # Task 1: Plot score distribution based on ground truth
    traits_gt_vs_score_df['ground_truth_present'] = traits_gt_vs_score_df['trait_gt'].apply(lambda x: 'Present' if x == 1 else 'Absent')
    
    plt.figure(figsize=(12, 8))
    ax = sns.violinplot(data=traits_gt_vs_score_df, x='trait', y='score', hue='ground_truth_present', split=True, inner='quartile')
    
    plt.title("Score Distribution by Trait Presence in Ground Truth")
    plt.xlabel("Trait")
    plt.ylabel("Score")
    plt.xticks(rotation=45, ha='right')
    
    # Update legend and axis labels
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles, labels=labels, title="Ground Truth")
    
    # Update x-tick labels
    trait_labels = [title_case_remove_underscores(t.get_text()) for t in ax.get_xticklabels()]
    ax.set_xticklabels(trait_labels)
    
    sns.despine()
    plt.tight_layout()
    
    output_path = f"{output_dir}/gt_vs_score_distribution.pdf"
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved ground truth vs. score distribution plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare binary vs score marking results.")
    parser.add_argument("--scam_digger_binary_annotation_dir", type=str, default="data/llm_data/scamdigger_scams_messages_marked_binary_greedy.jsonl")
    parser.add_argument("--scam_digger_score_annotation_dir", type=str, default="data/llm_data/scamdigger_scams_messages_marked_score_greedy.jsonl")
    parser.add_argument("--synthetics_binary_annotation_dir", type=str, default="data/llm_data/synthetics_ds_messages_marked_binary.jsonl")
    parser.add_argument("--synthetics_score_annotation_dir", type=str, default="data/llm_data/synthetics_ds_messages_marked_score.jsonl")

    # scenario file to check the presence of markers
    parser.add_argument("--synthetics_scam_scenario_dir", type=str, default="data/llm_data/synthetic_ds/scam_scenarios1000.json")
    parser.add_argument("--output_dir", type=str, default="results/analysis_scripts/binary_vs_score")
    args = parser.parse_args()

    scam_digger_df, traits = read_scam_digger(args.scam_digger_binary_annotation_dir, args.scam_digger_score_annotation_dir)
    mkdir_p(args.output_dir + "/scam_digger")
    score_distributions(scam_digger_df, traits, args.output_dir + "/scam_digger")

    traits_gt_vs_score_df, trait_binary_vs_score_df, traits = read_synthetics_ds(args.synthetics_score_annotation_dir, 
                                                                                 args.synthetics_binary_annotation_dir,
                                                                                 args.synthetics_scam_scenario_dir)
    mkdir_p(args.output_dir + "/synthetics")
    score_distributions(trait_binary_vs_score_df, traits, args.output_dir + "/synthetics")
    gt_llm_annotation_comparison(traits_gt_vs_score_df, traits, args.output_dir + "/synthetics")


if __name__ == "__main__":
    main()