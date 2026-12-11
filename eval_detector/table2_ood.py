"""Table 2 (OOD leave-one-out F1) with the ScamBridge vs Vanilla FT and non-LLM comparisons, and Table 3 (precision
and recall of Vanilla FT vs ScamBridge on EPhishLLM), rescored from the model outputs on each held-out test set.

    python -m eval_detector.table2_ood --table 2|3 [--runs DIR]

LLM columns come from config/evals/loo_performance_<dataset>.yaml; with --runs, a model's output in
DIR/table2_<dataset> replaces the saved output (column "src"). SVM and RoBERTa come from results/non_llm_ood
(eval_detector/non_llm_methods.py); with --runs, from DIR/table2_non_llm.
"""
import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from eval_detector.model_outputs import dec, labels, read_jsonl, resolve
from eval_detector.performance import compute_metrics, get_model_output_filename

# (name, rerun key, config/results suffix, non-LLM split)
DATASETS = [("PsyScam", "psyscam", "psyscam_1458", "romance_ephishllm_to_psyscam"),
            ("EPhishLLM", "ephishllm", "ephishllm_1000", "psyscam_romance_to_ephishllm"),
            ("Romance", "romance", "romance_scams_1000", "psyscam_ephishllm_to_romance")]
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


def checkpoints(suffix):
    """{output file stem: checkpoint} as configured now, and as recorded with the saved outputs."""
    configured = {get_model_output_filename(m.name)[:-6]: m.llm
                  for m in OmegaConf.load(f"config/evals/loo_performance_{suffix}.yaml").models}
    with open(saved_dir(suffix) / "performance_comparison.json") as f:
        recorded = {get_model_output_filename(m["name"])[:-6]: m["config"]["llm"] for m in json.load(f)["models"]}
    return configured, recorded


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
    cells, srcs, notes = {}, {}, []
    for dataset in DATASETS:
        name, _, suffix, _ = dataset
        configured, recorded = checkpoints(suffix)
        for group, model, stem in COLUMNS:
            path, src = output_path(dataset, stem, runs)
            cells[name, stem] = score(path)
            srcs.setdefault((group, model), set()).add(src)
            if stem not in NON_LLM and recorded[stem] != configured[stem]:
                notes.append((name, suffix, stem, src, configured[stem], recorded))

    print("Table 2: F1 on the held-out dataset")
    print(f"{'Method':<12}{'Model':<14}" + "".join(f"{d[0]:<11}" for d in DATASETS) + "src")
    for group, model, stem in COLUMNS:
        row = "".join(f"{dec(cells[name, stem]['f1']):<11}" for name, _, _, _ in DATASETS)
        print(f"{group:<12}{model:<14}{row}{'/'.join(sorted(srcs[group, model]))}")
    sizes = {name: {cells[name, stem]["n"] for _, _, stem in COLUMNS} for name, _, _, _ in DATASETS}
    print("test messages scored: " + ", ".join(f"{n} {'/'.join(map(str, sorted(s)))}" for n, s in sizes.items()))

    held_out, rerun = {}, any(note[3] == "rerun" for note in notes)
    for name, suffix, stem, src, now, recorded in notes:
        twin = next((s for s, ckpt in recorded.items() if ckpt == now), None)
        if src == "saved" and twin:
            held_out[name, stem] = score(saved_dir(suffix) / f"{twin}.jsonl")
    if held_out and not rerun:
        romance = [(model, dec(held_out["Romance", stem]["f1"])) for _, model, stem in COLUMNS
                   if ("Romance", stem) in held_out]
        print("\nRomance / ScamBridge: the saved outputs above come from checkpoints fine-tuned on PsyScam + Romance;\n"
              "the same saved run's held-out checkpoints (*_psyscam_ephishllm) score "
              f"{' / '.join(f1 for _, f1 in romance)}\n({' / '.join(m for m, _ in romance)}); "
              "--mode rerun evaluates the held-out checkpoints.")

    def vs_vanilla(f1):
        gaps = [f1(name, f"student-after-fine-tuning-OOD_{tag}") - f1(name, f"student-after-vanilla-fine-tuning-OOD_{tag}")
                for name, _, _, _ in DATASETS for _, tag in STUDENTS]
        return sum(g > 0 for g in gaps), 100 * sum(gaps) / len(gaps)

    wins, gain = vs_vanilla(lambda name, stem: cells[name, stem]["f1"])
    print("\nScamBridge vs Vanilla FT (from the cells above):")
    print(f"  ScamBridge beats Vanilla FT in {wins} of 9 cells")
    print(f"  average F1 gain over Vanilla FT: {gain:.2f} points")
    if held_out and not rerun:
        wins, gain = vs_vanilla(lambda name, stem: held_out.get((name, stem), cells[name, stem])["f1"])
        print(f"  with the held-out Romance ScamBridge outputs instead: {wins} of 9 cells, {gain:.2f} points")
    print("Non-LLM baselines vs the fine-tuned students:")
    for method in ("SVM", "RoBERTa"):
        for group in ("ScamBridge", "Vanilla FT"):
            prefix = dict(GROUPS)[group]
            below = sum(cells[name, method.lower()]["f1"] < cells[name, f"{prefix}_{tag}"]["f1"]
                        for name, _, _, _ in DATASETS for _, tag in STUDENTS)
            print(f"  {method} is below {group} in {below} of 9 cells")


def table3(runs):
    dataset = DATASETS[1]
    print("Table 3: precision and recall on EPhishLLM (held out)")
    print(f"{'Model':<14}{'Vanilla FT Prec':<17}{'Recall':<8}{'ScamBridge Prec':<17}{'Recall':<8}src")
    vanilla = []
    for model, tag in STUDENTS:
        cells, srcs = [], set()
        for prefix in (GROUPS[1][1], GROUPS[2][1]):
            path, src = output_path(dataset, f"{prefix}_{tag}", runs)
            m = score(path)
            cells += [m["precision"], m["recall"]]
            srcs.add(src)
        vanilla.append(cells[:2])
        print(f"{model:<14}" + "".join(f"{dec(v, 2):<{w}}" for v, w in zip(cells, (17, 8, 17, 8)))
              + "/".join(sorted(srcs)))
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
