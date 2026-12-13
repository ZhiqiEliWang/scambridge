"""Appendix table "Ablation of distillation components" and the F1 changes in the paragraph after it: Qwen3-0.6B
trained on PsyScam + Romance and tested on the 500 EPhishLLM test messages (held out), changing one distillation
component at a time.

    python -m eval_detector.ablation.held_out.table [--runs DIR]

With --runs, DIR/<adapter>.jsonl replaces the saved output (column "src").
"""
import argparse
from pathlib import Path

from eval_detector.ablation.evaluate import predictions
from eval_detector.metrics import scores
from eval_detector.model_outputs import dec, resolve

SAVED = Path("results/evals/ablation/held_out")
# (adapter, supervision, classification principle in the prompt, teacher filtering)
ROWS = [("qwen3_0.6b_loo_c8", "PT reasoning trace (ScamBridge)", True, True),
        ("qwen3_0.6b_loo_c6", "PT reasoning trace", True, False),
        ("qwen3_0.6b_loo_c7", "PT reasoning trace", False, True),
        ("qwen3_0.6b_loo_c5", "PT labels + evidence spans", True, True),
        ("qwen3_0.6b_loo_c4", "PT labels", True, True),
        ("qwen3_0.6b_loo_c2", "Scam labels (Vanilla FT)", False, True),
        ("qwen3_0.6b_loo_c1", "Scam labels (Vanilla FT)", False, False)]
NO_TRACE = ["qwen3_0.6b_loo_c5", "qwen3_0.6b_loo_c4", "qwen3_0.6b_loo_c2", "qwen3_0.6b_loo_c1"]


def f1(preds, ids):
    return scores([preds[i][0] for i in ids], [preds[i][1] for i in ids])["f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="directory with rerun outputs <adapter>.jsonl")
    args = ap.parse_args()

    preds, src = {}, {}
    for adapter, *_ in ROWS:
        path, src[adapter] = resolve(SAVED / f"{adapter}.jsonl", args.runs)
        preds[adapter] = predictions(path)
    ref = preds[ROWS[0][0]]
    # F1 change against ScamBridge, on the messages both outputs cover (all 500 unless --limit was used)
    delta = {a: 100 * (f1(preds[a], c) - f1(ref, c))
             for a, *_ in ROWS[1:] for c in [sorted(set(preds[a]) & set(ref))]}

    mark = {True: "yes", False: "no"}
    print("Ablation of distillation components: Qwen3-0.6B trained on PsyScam + Romance, tested on EPhishLLM (held out)")
    print(f"{'Supervision':<33}{'Principle':<11}{'Filtered':<10}{'n':>5}  {'F1':<6}{'dF1 vs ScamBridge (pp)':<24}src")
    for adapter, supervision, principle, filtered in ROWS:
        d = f"{delta[adapter]:+.1f}" if adapter in delta else ""
        print(f"{supervision:<33}{mark[principle]:<11}{mark[filtered]:<10}{len(preds[adapter]):>5}  "
              f"{dec(f1(preds[adapter], list(preds[adapter]))):<6}{d:<24}{src[adapter]}")
    no_trace = sorted(-delta[a] for a in NO_TRACE)
    print(f"\nremoving teacher filtering: {delta['qwen3_0.6b_loo_c6']:+.1f} pp; "
          f"removing the classification principle: {delta['qwen3_0.6b_loo_c7']:+.1f} pp")
    print(f"training on PT labels or scam labels without the reasoning trace reduces F1 by "
          f"{no_trace[0]:.1f} to {no_trace[-1]:.1f} pp")


if __name__ == "__main__":
    main()
