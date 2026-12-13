"""Appendix Figure 10 (messages containing each PT, by scenario and class) and the share of messages containing the
most common PTs. Same teacher PT labels and loader as Figure 2 (eval_detector/dataset_pt_count.py).

    python -m eval_detector.fig10_per_pt_counts --out DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from eval_detector import dataset_pt_count as dpc

SHARES = [("psyscam", "Pretext and Trust"), ("psyscam", "Authority and Impersonation"),
          ("ephishllm", "Pretext and Trust"), ("ephishllm", "Authority and Impersonation"), ("romance", "Liking")]
BENIGN, SCAM = "#0173B2", "#DE8F05"  # seaborn "colorblind" [0], [1], as in Figure 2


def per_pt_counts(name):
    """{1: {PT: messages}, 0: {PT: messages}} and the number of messages per class."""
    counts, n = {1: dict.fromkeys(dpc.PT_NAMES, 0), 0: dict.fromkeys(dpc.PT_NAMES, 0)}, {1: 0, 0: 0}
    for record in dpc.load_dataset_records(name, dpc.DEFAULT_TRAIN_DIR, dpc.DEFAULT_RESULTS_ROOT):
        pts = dpc.parse_teacher_pt_presence(record["raw_output"])
        if pts is None or record["ground_truth"] is None:
            continue
        label = int(record["ground_truth"])
        n[label] += 1
        for pt, present in pts.items():
            counts[label][pt] += present
    return counts, n


def plot(data, out):
    nimbus = Path("/usr/share/fonts/opentype/urw-base35")
    for f in ("NimbusRoman-Regular.otf", "NimbusRoman-Bold.otf"):
        if (nimbus / f).exists():
            fm.fontManager.addfont(nimbus / f)
    plt.rcdefaults()  # dataset_pt_count applies the seaborn paper style, which this figure does not use
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
        "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8, "xtick.color": "#333333", "ytick.color": "#333333",
    })
    names = list(dpc.DATASET_SPECS)
    total = {pt: sum(data[d][0][label][pt] for d in names for label in (0, 1)) for pt in dpc.PT_NAMES}
    pts = sorted(dpc.PT_NAMES, key=lambda pt: total[pt])  # most frequent at the top
    fig, axes = plt.subplots(1, len(names), figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
    h = 0.38
    for ax, name in zip(axes, names):
        counts, n = data[name]
        xmax = max(n.values())
        for i, pt in enumerate(pts):
            for y, v, color, label in ((i + h / 2 + 0.02, counts[1][pt], SCAM, "Scam"),
                                       (i - h / 2 - 0.02, counts[0][pt], BENIGN, "Benign")):
                ax.barh(y, v, height=h, color=color, label=label if i == 0 else None)
                ax.text(v + xmax * 0.015, y, str(v), va="center", ha="left", fontsize=5.5, color="#333333")
        ax.set_xlim(0, xmax * 1.16)
        ax.set_title(f"{dpc.DATASET_SPECS[name]['plot_title']} ($n$={n[1]}/{n[0]})")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(pts)))
    axes[0].set_yticklabels(pts)
    fig.supxlabel("Number of Messages", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="lower right", frameon=True, edgecolor="#cccccc")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory for the PDF and the JSON counts")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {name: per_pt_counts(name) for name in dpc.DATASET_SPECS}
    plot(data, out / "per_pt_counts.pdf")
    (out / "per_pt_counts.json").write_text(json.dumps(
        {name: {"n": {"scam": n[1], "benign": n[0]},
                "per_pt": {pt: {"scam": counts[1][pt], "benign": counts[0][pt]} for pt in dpc.PT_NAMES}}
         for name, (counts, n) in data.items()}, indent=1) + "\n")

    print("Figure 10: messages containing each PT, scam / benign")
    print(f"{'PT':<29}" + "".join(f"{dpc.DATASET_SPECS[name]['display_name']:<12}" for name in data))
    for pt in dpc.PT_NAMES:
        print(f"{pt:<29}" + "".join(f"{f'{counts[1][pt]}/{counts[0][pt]}':<12}" for counts, _ in data.values()))
    print(f"Figure written to {out / 'per_pt_counts.pdf'}")

    print("\nShare of the messages of each class that contain the PT")
    for name, pt in SHARES:
        if name not in data:
            continue
        counts, n = data[name]
        got = [counts[label][pt] / n[label] for label in (1, 0)]
        print(f"  {dpc.DATASET_SPECS[name]['plot_title']:<16}{pt:<29}scam {got[0]:.1%}, benign {got[1]:.1%}")


if __name__ == "__main__":
    main()
