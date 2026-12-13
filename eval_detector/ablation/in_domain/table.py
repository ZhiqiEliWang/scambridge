"""In-domain distillation ablation: Qwen3-1.7B trained and tested on PsyScam (729 test messages), ScamBridge (C8)
against generic reasoning distillation without the PT taxonomy (C3). The ScamBridge adapter is the in-domain
detector of the evasion experiment (eval_detector/adversarial).

    python -m eval_detector.ablation.in_domain.table [--runs DIR]

With --runs, DIR/<adapter>.jsonl replaces the saved output (column "src").
"""
import argparse
from pathlib import Path

from eval_detector.ablation.evaluate import predictions
from eval_detector.metrics import scores
from eval_detector.model_outputs import dec, resolve

SAVED = Path("results/evals/ablation/in_domain")
ROWS = [("qwen3_1.7b_c8", "PT reasoning trace (ScamBridge)"),
        ("qwen3_1.7b_c3", "Generic reasoning trace, no PTs")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="directory with rerun outputs <adapter>.jsonl")
    args = ap.parse_args()

    print("In-domain distillation ablation: Qwen3-1.7B trained and tested on PsyScam")
    print(f"{'Supervision':<33}{'n':>5}  {'F1':<6}{'Precision':<11}{'Recall':<8}{'FPR':<7}src")
    for adapter, supervision in ROWS:
        path, src = resolve(SAVED / f"{adapter}.jsonl", args.runs)
        preds = list(predictions(path).values())
        s = scores([g for g, _ in preds], [p for _, p in preds])
        print(f"{supervision:<33}{s['n']:>5}  {dec(s['f1']):<6}{dec(s['precision']):<11}{dec(s['recall']):<8}"
              f"{s['fpr']:<7.1%}{src}")


if __name__ == "__main__":
    main()
