"""Table 2 (OOD leave-one-out F1) and Table 3 (precision
and recall of Vanilla FT vs ScamBridge on EPhishLLM), rescored from the model outputs on each held-out test set.

    python -m eval_detector.table2_ood --table 2|3 [--runs DIR]

LLM columns come from config/evals/loo_performance_<dataset>.yaml; with --runs, a model's output in
DIR/table2_<dataset> replaces the saved output. SVM and RoBERTa come from results/non_llm_ood
(eval_detector/non_llm_methods.py); with --runs, from DIR/table2_non_llm.
"""
import argparse
from pathlib import Path

from data import WITH_ROMANCE
from eval_detector.model_outputs import dec, labels, read_jsonl, resolve
from eval_detector.performance import compute_metrics

# (name, rerun key, config/results suffix, non-LLM split)
DATASETS = [("PsyScam", "psyscam", "psyscam_1458", "romance_ephishllm_to_psyscam"),
            ("EPhishLLM", "ephishllm", "ephishllm_1000", "psyscam_romance_to_ephishllm")]
if WITH_ROMANCE:
    DATASETS.append(("Romance", "romance", "romance_scams_1000", "psyscam_ephishllm_to_romance"))
STUDENTS = [("Qwen3-0.6B", "qwen3_0.6b"), ("Qwen3-1.7B", "qwen3_1.7b"), ("DS-R1-1.5B", "ds_r1_1.5b")]
GROUPS = [("Zero-Shot", "student-w-vanilla-prompt"), ("Vanilla FT", "student-after-vanilla-fine-tuning-OOD"),
          ("ScamBridge", "student-after-fine-tuning-OOD")]
# (group, model, output file stem or non-LLM method)
COLUMNS = [("Teacher", "gpt-oss-120B", "teacher-model_gpt-oss_120b"),
           ("Non-LLM", "SVM", "svm"), ("Non-LLM", "RoBERTa", "roberta")]
COLUMNS += [(group, model, f"{prefix}_{tag}") for group, prefix in GROUPS for model, tag in STUDENTS]
NON_LLM = ("svm", "roberta")


def saved_dir(suffix):
    return Path(f"results/evals/loo/performance_{suffix}")


def output_path(dataset, stem, runs):
    _, key, suffix, split = dataset
    if stem in NON_LLM:
        run = f"{stem}_{split}"
        return resolve(f"results/non_llm_ood/{run}/{stem}_predictions.jsonl", runs and f"{runs}/table2_non_llm/{run}")
    return resolve(saved_dir(suffix) / f"{stem}.jsonl", runs and f"{runs}/table2_{key}")


def score(path):
    y, p = labels(read_jsonl(path))
    return compute_metrics(p, y) | {"n": len(y)}


def table2(runs):
    cells = {(dataset[0], stem): score(output_path(dataset, stem, runs))
             for dataset in DATASETS for _, _, stem in COLUMNS}

    print("Table 2: F1 by test dataset")
    print(f"{'Method':<12}{'Model':<14}" + "".join(f"{d[0]:<11}" for d in DATASETS).rstrip())
    for group, model, stem in COLUMNS:
        row = "".join(f"{dec(cells[name, stem]['f1']):<11}" for name, _, _, _ in DATASETS)
        print(f"{group:<12}{model:<14}{row.rstrip()}")
    sizes = {name: {cells[name, stem]["n"] for _, _, stem in COLUMNS} for name, _, _, _ in DATASETS}
    print("test messages scored: " + ", ".join(f"{n} {'/'.join(map(str, sorted(s)))}" for n, s in sizes.items()))


def table3(runs):
    dataset = DATASETS[1]
    print("Table 3: precision and recall on EPhishLLM (held out)")
    print(f"{'Model':<14}{'Vanilla FT Prec':<17}{'Recall':<8}{'ScamBridge Prec':<17}Recall")
    vanilla = []
    for model, tag in STUDENTS:
        cells = []
        for prefix in (GROUPS[1][1], GROUPS[2][1]):
            m = score(output_path(dataset, f"{prefix}_{tag}", runs))
            cells += [m["precision"], m["recall"]]
        vanilla.append(cells[:2])
        print(f"{model:<14}" + "".join(f"{dec(v, 2):<{w}}" for v, w in zip(cells, (17, 8, 17, 8))).rstrip())
    print(f"\nVanilla FT on EPhishLLM: "
          f"precision {min(p for p, _ in vanilla):.3f}-{max(p for p, _ in vanilla):.3f}, "
          f"recall {min(r for _, r in vanilla):.3f}-{max(r for _, r in vanilla):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["2", "3"], required=True)
    ap.add_argument("--runs", help="rerun root (outputs/runs by default); its table2_* outputs replace the saved ones")
    args = ap.parse_args()
    (table2 if args.table == "2" else table3)(args.runs)


if __name__ == "__main__":
    main()
