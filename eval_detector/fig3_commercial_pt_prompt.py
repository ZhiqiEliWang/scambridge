"""Figure 3 (commercial models with the plain vs the PT-guided prompt) and a paired bootstrap of the F1 difference
(729 messages, 10,000 resamples).

    python -m eval_detector.fig3_commercial_pt_prompt --out DIR [--runs DIR]

Writes DIR/proprietory_model_perf.pdf. With --runs, a run's output in DIR/fig3 replaces the saved one.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config.viz_config import save_fig, set_paper_style
from eval_detector.metrics import paired_bootstrap_f1, scores
from eval_detector.model_outputs import read_jsonl, resolve
from eval_detector.performance import get_model_output_filename

MODELS = {
    "gpt-5.1-reasoning": "GPT-5.1\n(R)",
    "gpt-5.1-no-reasoning": "GPT-5.1\n(NR)",
    "gpt-5-mini-reasoning": "GPT-5\n-mini(R)",
    "gemini-2.5-pro-reasoning": "Gemini-2.5\n-pro (R)",
    "claude-haiku-4.5-reasoning": "Haiku-4.5\n(R)",
}

SAVED = "results/evals/proprietory_models/psyscam_1458"
LABELS = {
    "gpt-5.1-reasoning": "GPT-5.1, reasoning",
    "gpt-5.1-no-reasoning": "GPT-5.1, no reasoning",
    "gpt-5-mini-reasoning": "GPT-5-mini, reasoning",
    "gemini-2.5-pro-reasoning": "Gemini-2.5-pro, reasoning",
    "claude-haiku-4.5-reasoning": "Haiku-4.5, reasoning",
}


def plot(f1s, path):
    """f1s: plain run name -> (F1 without PT, F1 with PT)."""
    set_paper_style()
    df = pd.DataFrame([{"Model": MODELS[name], "Prompting": prompting, "F1": value}
                       for name, pair in f1s.items() for prompting, value in zip(("Without PT", "With PT"), pair)])
    fig, ax = plt.subplots()
    sns.barplot(data=df, x="Model", y="F1", hue="Prompting", ax=ax, saturation=1, palette="colorblind")
    ax.set_ylabel("F1 Score")
    ax.set_xlabel("")
    ax.set_ylim(0.6, 1.0)
    for container in ax.containers:
        ax.bar_label(container, fmt=lambda x: f"{x:.2f}".lstrip("0"), padding=1)
    ax.legend(title="", loc="lower right", framealpha=0.9)
    save_fig(path, fig)
    plt.close(fig)


def load(path):
    """sample_idx -> (ground truth, prediction); an errored output counts as legitimate (0)."""
    return {r["sample_idx"]: (int(r["ground_truth"]), 0 if r.get("error") else int(r["prediction"]))
            for r in read_jsonl(path)}


def compare(path_plain, path_pt):
    """F1 of the plain and the PT-guided run on their common messages, and the paired bootstrap of the difference."""
    a, b = load(path_plain), load(path_pt)
    ids = sorted(set(a) & set(b))
    assert all(a[i][0] == b[i][0] for i in ids), "ground truth differs between files"
    y = [a[i][0] for i in ids]
    plain, pt = [a[i][1] for i in ids], [b[i][1] for i in ids]
    res = paired_bootstrap_f1(y, plain, pt)
    res["f1_plain"], res["f1_pt"] = scores(y, plain)["f1"], scores(y, pt)["f1"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", help="rerun root (outputs/runs by default); its fig3/ outputs replace the saved ones")
    args = ap.parse_args()

    f1s, boot = {}, {}
    print(f"{'Model':<28}{'F1 without PT':<15}{'F1 with PT':<12}{'n':>4}")
    rerun_dir = args.runs and f"{args.runs}/fig3"
    for name in MODELS:
        plain, pt = (resolve(f"{SAVED}/{get_model_output_filename(n)}", rerun_dir) for n in (name, f"{name}-pt"))
        r = compare(plain, pt)
        boot[name], f1s[name] = r, (r["f1_plain"], r["f1_pt"])
        print(f"{LABELS[name]:<28}{r['f1_plain']:<15.4f}{r['f1_pt']:<12.4f}{r['n']:>4}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    plot(f1s, f"{args.out}/proprietory_model_perf.pdf")

    print("\nPaired bootstrap, PT minus plain F1 (10,000 resamples of the messages, seed 0):")
    for name, r in boot.items():
        p = "p<.001" if r["p"] < .001 else f"p={r['p']:.2f}".replace("0.", ".")
        print(f"  {LABELS[name]:<28}{100 * r['diff']:+.1f} pp [{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}]  {p}")
    sig = {n: r for n, r in boot.items() if r["p"] < .05}
    diffs = sorted(100 * r["diff"] for r in sig.values())
    print(f"  significant gains: {len(sig)} of {len(boot)}, {diffs[0]:+.1f} to {diffs[-1]:+.1f} pp, "
          f"p<={max(r['p'] for r in sig.values()):.2f}")
    r = boot["gpt-5.1-reasoning"]
    print(f"  GPT-5.1 with reasoning: {100 * r['diff']:+.1f} pp, p={r['p']:.2f}")


if __name__ == "__main__":
    main()
