"""Table 1 (PsyScam detection) and macro-F1, rescored from the model outputs on the 729 PsyScam test messages.

    python -m eval_detector.table1_detection [--runs DIR]

Student rows come from config/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_1458.yaml; the teacher and the
commercial rows are the plain-prompt reasoning runs of config/evals/proprietary_models_psyscam_1458.yaml. With
--runs, a model's output in DIR/table1 or DIR/fig3 replaces the saved output (column "src").
"""
import argparse

from sklearn.metrics import f1_score

from eval_detector.model_outputs import dec, labels, read_jsonl, resolve
from eval_detector.performance import compute_metrics

STUDENTS = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
COMMERCIAL = "results/evals/proprietory_models/psyscam_1458"
FAMILIES = [("Qwen3", "0.6B", "qwen3_0.6b"), ("Qwen3", "1.7B", "qwen3_1.7b"), ("DeepSeek-R1", "1.5B", "deepseek-r1_1.5b"),
            ("Gemma3", "1B", "gemma3_1b"), ("Llama3.2", "1B", "llama3.2_1b")]
STUDENT_SECTIONS = [("Zero-Shot", "student-w-vanilla-prompt"),
                    ("Fraud R1 Helpful Assistant", "student-w-fraud-r1-helpful-assistance-prompt"),
                    ("ScamBridge (Ours)", "student-after-fine-tuning-ID")]

# (section, model, size, output file, rerun subdir)
ROWS = [("Teacher Model (Reference)", "gpt-oss", "120B", f"{COMMERCIAL}/gpt-oss-120b-reasoning.jsonl", "fig3"),
        ("Commercial Models", "GPT-5.1", "--", f"{COMMERCIAL}/gpt-5.1-reasoning.jsonl", "fig3"),
        ("Commercial Models", "GPT-5-mini", "--", f"{COMMERCIAL}/gpt-5-mini-reasoning.jsonl", "fig3"),
        ("Commercial Models", "Gemini-2.5-pro", "--", f"{COMMERCIAL}/gemini-2.5-pro-reasoning.jsonl", "fig3"),
        ("Commercial Models", "Haiku-4.5", "--", f"{COMMERCIAL}/claude-haiku-4.5-reasoning.jsonl", "fig3")]
ROWS += [(section, model, size, f"{STUDENTS}/{prefix}_{tag}.jsonl", "table1")
         for section, prefix in STUDENT_SECTIONS for model, size, tag in FAMILIES]


def score(path):
    y, p = labels(read_jsonl(path))
    m = compute_metrics(p, y)
    return m["f1"], m["precision"], m["recall"], f1_score(y, p, average="macro"), len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="rerun root (outputs/runs by default); its table1/ and fig3/ outputs replace the saved ones")
    args = ap.parse_args()

    results, section = [], None
    print(f"{'Model':<16}{'Size':<6}{'F1':<11}{'Precision':<11}{'Recall':<11}{'macro-F1':<10}{'n':>4}  src")
    for sec, model, size, saved, subdir in ROWS:
        path, src = resolve(saved, args.runs and f"{args.runs}/{subdir}")
        f1, prec, rec, macro, n = score(path)
        results.append((sec, model, size, f1, macro))
        if sec != section:
            section = sec
            print(f"-- {sec}")
        print(f"{model:<16}{size:<6}" + "".join(f"{dec(v):<11}" for v in (f1, prec, rec))
              + f"{dec(macro):<10}{n:>4}  {src}")

    by_section = {(sec, model, size): (f1, macro) for sec, model, size, f1, macro in results}
    ours = {(m, s): by_section[("ScamBridge (Ours)", m, s)][1] for m, s, _ in FAMILIES}
    best = all(ours[(m, s)] > by_section[(sec, m, s)][1]
               for m, s, _ in FAMILIES for sec, _ in STUDENT_SECTIONS[:2])
    q17 = ours[("Qwen3", "1.7B")]
    above = [model for sec, model, size, _, macro in results
             if sec in ("Teacher Model (Reference)", "Commercial Models") and macro >= q17]
    print("\nMacro-F1 (an errored or unparsed output counts as prediction 0):")
    print(f"  ScamBridge has the highest macro-F1 in every model family (vs Zero-Shot, Fraud R1): {best}")
    print(f"  ScamBridge Qwen3-1.7B ({dec(q17)}) is below only: {', '.join(above) or 'none'}")


if __name__ == "__main__":
    main()
