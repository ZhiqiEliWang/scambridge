"""Figure 3: F1 of commercial models with the plain and the PT-guided prompt on the PsyScam test split.

    python -m eval_detector.plot_proprietory_model_perf [output_dir]
Reads the runs of config/evals/proprietary_models_psyscam_1458.yaml and writes proprietory_model_perf.pdf.
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from omegaconf import OmegaConf

from config.viz_config import save_fig, set_paper_style
from eval_detector.performance import compute_metrics, load_model_results

CONFIG = "config/evals/proprietary_models_psyscam_1458.yaml"
# plain-prompt run -> x tick label; each run has a "<run>-pt" twin with the PT-guided prompt
MODELS = {
    "gpt-5.1-reasoning": "GPT-5.1\n(R)",
    "gpt-5.1-no-reasoning": "GPT-5.1\n(NR)",
    "gpt-5-mini-reasoning": "GPT-5\n-mini(R)",
    "gemini-2.5-pro-reasoning": "Gemini-2.5\n-pro (R)",
    "claude-haiku-4.5-reasoning": "Haiku-4.5\n(R)",
}


def f1(output_dir, name):
    rows = load_model_results(output_dir, name)
    return compute_metrics([r["prediction"] for r in rows], [r["ground_truth"] for r in rows])["f1"]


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


def main(output_dir="."):
    runs = OmegaConf.load(CONFIG).output_directory
    plot({name: (f1(runs, name), f1(runs, f"{name}-pt")) for name in MODELS}, f"{output_dir}/proprietory_model_perf.pdf")


if __name__ == "__main__":
    main(*sys.argv[1:])
