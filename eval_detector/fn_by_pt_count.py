"""
Rebuttal analysis: are false negatives concentrated in low-PT scam messages?

Reviewer concern: "real scam messages also might not have any persuasion
techniques whatsoever ... relying solely on such techniques might cause false
negatives too."

This script segments *scam-labelled* messages by how many psychological
techniques (PTs) they carry, then reports the false negative rate (FNR) of each
detector within each segment. SPADE (PT-guided) is compared against detectors
that never see the PT taxonomy (vanilla prompting, Fraud-R1 helpful-assistant
prompting, and label-only "vanilla" fine-tuning).

If PT reliance were the cause of missed scams, SPADE's FNR should climb on
low-PT messages *faster* than a non-PT detector's. The script tests exactly
that with:
1. per-segment FNR + Wilson 95% CIs,
2. a within-model logistic trend of FN on PT count,
3. paired McNemar tests (SPADE vs. each non-PT baseline) inside the low-PT
   segment,
4. a difference-in-differences logistic interaction (is_spade x low_pt) with
   sample-clustered standard errors.

PT counts come either from the PsyScam ground-truth annotations (`--pt-source
gt`, PsyScam only) or from an LLM's PT extraction -- the teacher's, a named
detector's, or each detector's own (`--pt-source teacher|model|self`).

Tables print to stdout; the JSON holds every number, and the figure is written
as PDF.

Examples:
    python -m eval_detector.fn_by_pt_count
    python -m eval_detector.fn_by_pt_count \
        --results-dir results/evals/loo/performance_romance_scams_1000 \
        --dataset-label romance --pt-source teacher
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from llm_query.response_handlers import handle_response_with_pydantic
from llm_query.templates import ScamClassificationResponse


PT_NAMES = [
    "Authority and Impersonation",
    "Consistency",
    "Fear and Intimidation",
    "Liking",
    "Phantom Riches",
    "Pretext and Trust",
    "Reciprocity",
    "Social Proof",
    "Urgency and Scarcity",
]

DEFAULT_RESULTS_DIR = "results/evals/ID_performance_fine_tun_vs_non_finetune_psyscam_hybrid_1458"
DEFAULT_TEACHER_NAME = "teacher-model (gpt-oss:120b)"
DEFAULT_GT_PT_FILE = "data/hybrid_data/clean_psyscam_hybrid.jsonl"

# (display name, results-file model name, uses PT taxonomy?)
PRESETS: Dict[str, List[Tuple[str, str, bool]]] = {
    # In-distribution PsyScam run: SPADE vs. prompting baselines.
    "id": [
        ("ScamBridge 1.7B", "student-after-fine-tuning-ID (qwen3:1.7b)", True),
        ("ScamBridge 0.6B", "student-after-fine-tuning-ID (qwen3:0.6b)", True),
        ("PT prompt, no FT 1.7B", "student-b4-fine-tuning (qwen3:1.7b)", True),
        ("Vanilla prompt 1.7B", "student-w-vanilla-prompt (qwen3:1.7b)", False),
        ("Vanilla prompt 0.6B", "student-w-vanilla-prompt (qwen3:0.6b)", False),
        ("Fraud-R1 prompt 1.7B", "student-w-fraud-r1-helpful-assistance-prompt (qwen3:1.7b)", False),
        ("Teacher gpt-oss-120B", DEFAULT_TEACHER_NAME, True),
    ],
    # Leave-one-out run: PT-guided FT vs. label-only FT on identical data.
    "loo": [
        ("ScamBridge 1.7B", "student-after-fine-tuning-ID (qwen3:1.7b)", True),
        ("ScamBridge 0.6B", "student-after-fine-tuning-ID (qwen3:0.6b)", True),
        ("ScamBridge-OOD 1.7B", "student-after-fine-tuning-OOD (qwen3:1.7b)", True),
        ("ScamBridge-OOD 0.6B", "student-after-fine-tuning-OOD (qwen3:0.6b)", True),
        ("Vanilla FT 1.7B", "student-after-vanilla-fine-tuning-ID (qwen3:1.7b)", False),
        ("Vanilla FT 0.6B", "student-after-vanilla-fine-tuning-ID (qwen3:0.6b)", False),
        ("Vanilla FT-OOD 1.7B", "student-after-vanilla-fine-tuning-OOD (qwen3:1.7b)", False),
        ("Vanilla FT-OOD 0.6B", "student-after-vanilla-fine-tuning-OOD (qwen3:0.6b)", False),
        ("Vanilla prompt 1.7B", "student-w-vanilla-prompt (qwen3:1.7b)", False),
        ("Teacher gpt-oss-120B", DEFAULT_TEACHER_NAME, True),
    ],
}

# The Romance eval config swaps the ID/OOD labels: its "student-after-fine-tuning-OOD"
# entry points at qwen3_*_psyscam_romance, which was trained *with* Romance, while
# the romance-held-out checkpoint (qwen3_*_psyscam_ephishllm) is filed under "ID".
# This preset maps the display names back onto the checkpoints they actually are.
PRESETS["loo_romance"] = [
    ("ScamBridge (romance held out) 1.7B", "student-after-fine-tuning-ID (qwen3:1.7b)", True),
    ("ScamBridge (romance held out) 0.6B", "student-after-fine-tuning-ID (qwen3:0.6b)", True),
    ("ScamBridge (romance in train) 0.6B", "student-after-fine-tuning-OOD (qwen3:0.6b)", True),
    ("Vanilla FT (romance held out) 1.7B", "student-after-vanilla-fine-tuning-OOD (qwen3:1.7b)", False),
    ("Vanilla FT (romance held out) 0.6B", "student-after-vanilla-fine-tuning-OOD (qwen3:0.6b)", False),
    ("Vanilla prompt 1.7B", "student-w-vanilla-prompt (qwen3:1.7b)", False),
    ("Teacher gpt-oss-120B", DEFAULT_TEACHER_NAME, True),
]

DEFAULT_MODELS = PRESETS["id"]

# Segment edges over PT count: label -> (min_inclusive, max_inclusive)
DEFAULT_SEGMENTS: List[Tuple[str, int, int]] = [
    ("0-1", 0, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4", 4, 4),
    ("5+", 5, 99),
]
DEFAULT_LOW_PT_THRESHOLD = 2


def get_model_output_filename(model_name: str) -> str:
    safe_name = (
        model_name.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(":", "_")
        .replace("/", "_")
    )
    return f"{safe_name}.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r") as f:
        return [json.loads(line) for line in f]


def parse_pt_presence(raw_output: Optional[str]) -> Optional[Dict[str, int]]:
    if not raw_output:
        return None

    parsed = handle_response_with_pydantic(ScamClassificationResponse, raw_output)
    if "error" in parsed:
        return None

    features = parsed.get("features", {})
    return {
        pt_name: 1 if str(features.get(pt_name, "")).strip() else 0
        for pt_name in PT_NAMES
    }


def load_gt_pt_counts(gt_file: Path) -> Dict[int, int]:
    """PsyScam human PT annotations, keyed by message id."""
    counts: Dict[int, int] = {}
    with gt_file.open("r") as f:
        for line in f:
            entry = json.loads(line)
            counts[int(entry["id"])] = int(sum(int(v) for v in entry["features"].values()))
    return counts


def load_model_pt_counts(model_path: Path) -> Tuple[Dict[int, int], int]:
    """PT counts extracted by a model's own output, keyed by sample_idx."""
    counts: Dict[int, int] = {}
    unparseable = 0
    for row in load_jsonl(model_path):
        pts = parse_pt_presence(row.get("raw_output"))
        if pts is None:
            unparseable += 1
            continue
        counts[int(row["sample_idx"])] = int(sum(pts.values()))
    return counts, unparseable


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (max(0.0, center - half), min(1.0, center + half))


def segment_of(pt_count: int, segments: Sequence[Tuple[str, int, int]]) -> Optional[str]:
    for label, lo, hi in segments:
        if lo <= pt_count <= hi:
            return label
    return None


def build_fn_table(
    scam_rows: Dict[int, int],
    benign_rows: Dict[int, int],
    pt_counts: Dict[int, int],
    segments: Sequence[Tuple[str, int, int]],
) -> Dict[str, Any]:
    """Per-segment FNR on scams and FPR on benign messages binned the same way.

    Binning benign messages by their own PT count is the fairness control: a
    detector that simply read "few PTs -> benign" would flag almost nothing in
    the low-PT band, so its FPR there would collapse toward zero while its FNR
    climbed. Reporting both rates per band keeps that pattern visible without
    compressing them into a single score.
    """
    per_segment: Dict[str, Dict[str, Any]] = {}
    for label, _, _ in segments:
        per_segment[label] = {"n": 0, "fn": 0, "n_benign": 0, "fp": 0}

    n_total = fn_total = nb_total = fp_total = 0
    for sample_idx, prediction in scam_rows.items():
        pt_count = pt_counts.get(sample_idx)
        label = segment_of(pt_count, segments) if pt_count is not None else None
        if label is None:
            continue
        is_fn = int(prediction == 0)
        per_segment[label]["n"] += 1
        per_segment[label]["fn"] += is_fn
        n_total += 1
        fn_total += is_fn

    for sample_idx, prediction in benign_rows.items():
        pt_count = pt_counts.get(sample_idx)
        label = segment_of(pt_count, segments) if pt_count is not None else None
        if label is None:
            continue
        is_fp = int(prediction == 1)
        per_segment[label]["n_benign"] += 1
        per_segment[label]["fp"] += is_fp
        nb_total += 1
        fp_total += is_fp

    for stats in per_segment.values():
        n, fn, nb, fp = stats["n"], stats["fn"], stats["n_benign"], stats["fp"]
        stats["fnr"] = (fn / n) if n else float("nan")
        stats["fnr_ci95"] = list(wilson_interval(fn, n))
        stats["tpr"] = (1 - fn / n) if n else float("nan")
        stats["fpr"] = (fp / nb) if nb else float("nan")

    overall_lo, overall_hi = wilson_interval(fn_total, n_total)
    tpr = (1 - fn_total / n_total) if n_total else float("nan")
    fpr = (fp_total / nb_total) if nb_total else float("nan")
    return {
        "per_segment": per_segment,
        "overall": {
            "n": n_total,
            "fn": fn_total,
            "fnr": (fn_total / n_total) if n_total else float("nan"),
            "fnr_ci95": [overall_lo, overall_hi],
            "tpr": tpr,
            "n_benign": nb_total,
            "fp": fp_total,
            "fpr": fpr,
        },
    }


def logistic_trend(
    pt_counts_vec: Sequence[int], fn_vec: Sequence[int]
) -> Dict[str, Any]:
    """Logistic fit of FN ~ pt_count. Negative slope => more FN at low PT counts."""
    import statsmodels.api as sm

    y = np.asarray(fn_vec, dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        return {"slope": None, "p_value": None, "note": "degenerate outcome (all/no FN)"}
    X = sm.add_constant(np.asarray(pt_counts_vec, dtype=float))
    try:
        model = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    except Exception as exc:  # pragma: no cover - numeric edge cases
        return {"slope": None, "p_value": None, "note": f"fit failed: {exc}"}
    return {
        "slope": float(model.params[1]),
        "odds_ratio_per_pt": float(np.exp(model.params[1])),
        "p_value": float(model.pvalues[1]),
        "note": "negative slope => FN concentrated in low-PT messages",
    }


def fisher_low_vs_high(
    fn_map: Dict[int, int],
    benign_preds: Dict[int, int],
    pt_counts: Dict[int, int],
    keys: Sequence[int],
    threshold: int,
) -> Dict[str, Any]:
    """Does this detector miss more scams when PTs are scarce? (within-model)

    Pools the sparse PT=0-1 band into PT <= threshold so the benign support is
    large enough to also report a stable FPR for each side of the split.
    """
    from scipy.stats import fisher_exact

    low_fn = sum(fn_map[k] for k in keys if pt_counts[k] <= threshold)
    low_n = sum(1 for k in keys if pt_counts[k] <= threshold)
    high_fn = sum(fn_map[k] for k in keys if pt_counts[k] > threshold)
    high_n = sum(1 for k in keys if pt_counts[k] > threshold)
    table = [[low_fn, low_n - low_fn], [high_fn, high_n - high_fn]]
    odds_ratio, p_value = fisher_exact(table)

    benign_keys = [k for k in benign_preds if k in pt_counts]
    low_bn = sum(1 for k in benign_keys if pt_counts[k] <= threshold)
    low_fp = sum(benign_preds[k] for k in benign_keys if pt_counts[k] <= threshold)
    high_bn = sum(1 for k in benign_keys if pt_counts[k] > threshold)
    high_fp = sum(benign_preds[k] for k in benign_keys if pt_counts[k] > threshold)

    return {
        "low_n": low_n,
        "low_fn": low_fn,
        "low_fnr": (low_fn / low_n) if low_n else float("nan"),
        "low_benign_n": low_bn,
        "low_fp": low_fp,
        "low_fpr": (low_fp / low_bn) if low_bn else float("nan"),
        "high_n": high_n,
        "high_fn": high_fn,
        "high_fnr": (high_fn / high_n) if high_n else float("nan"),
        "high_benign_n": high_bn,
        "high_fp": high_fp,
        "high_fpr": (high_fp / high_bn) if high_bn else float("nan"),
        "odds_ratio_low_over_high": float(odds_ratio),
        "p_value": float(p_value),
        "note": "OR > 1 => this detector misses proportionally more low-PT scams",
    }


def mcnemar_paired(
    fn_a: Dict[int, int], fn_b: Dict[int, int], keys: Iterable[int]
) -> Dict[str, Any]:
    """Paired test of FN counts between two detectors on the same messages."""
    from statsmodels.stats.contingency_tables import mcnemar

    keys = list(keys)
    b = sum(1 for k in keys if fn_a[k] == 1 and fn_b[k] == 0)  # only A misses
    c = sum(1 for k in keys if fn_a[k] == 0 and fn_b[k] == 1)  # only B misses
    both = sum(1 for k in keys if fn_a[k] == 1 and fn_b[k] == 1)
    neither = len(keys) - b - c - both
    table = [[neither, c], [b, both]]
    result = mcnemar(table, exact=True)
    return {
        "n_pairs": len(keys),
        "only_a_misses": b,
        "only_b_misses": c,
        "both_miss": both,
        "neither_misses": neither,
        "p_value": float(result.pvalue),
    }


def did_interaction(
    fn_spade: Dict[int, int],
    fn_baseline: Dict[int, int],
    pt_counts: Dict[int, int],
    keys: Sequence[int],
    low_pt_threshold: int,
) -> Dict[str, Any]:
    """Logistic FN ~ is_spade * low_pt with sample-clustered SEs.

    A positive interaction would mean SPADE degrades more than the non-PT
    baseline when PTs are scarce -- the reviewer's hypothesis.
    """
    import statsmodels.api as sm

    rows = []
    for k in keys:
        low = 1.0 if pt_counts[k] <= low_pt_threshold else 0.0
        rows.append((1.0, 1.0, low, low, fn_spade[k], k))
        rows.append((1.0, 0.0, low, 0.0, fn_baseline[k], k))
    arr = np.asarray([r[:5] for r in rows], dtype=float)
    groups = np.asarray([r[5] for r in rows])
    X, y = arr[:, :4], arr[:, 4]
    if y.sum() == 0 or y.sum() == len(y):
        return {"interaction_coef": None, "p_value": None, "note": "degenerate outcome"}
    try:
        model = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups}
        )
    except Exception as exc:  # pragma: no cover
        return {"interaction_coef": None, "p_value": None, "note": f"fit failed: {exc}"}
    # Any empty cell in the 2x2x2 design means the MLE is on the boundary and
    # the coefficient/p-value are meaningless; flag rather than report them.
    cells = {}
    for arm, fn_map in (("spade", fn_spade), ("baseline", fn_baseline)):
        for seg in (0, 1):
            sel = [k for k in keys if (pt_counts[k] <= low_pt_threshold) == bool(seg)]
            cells[f"{arm}_low{seg}"] = {
                "n": len(sel),
                "fn": int(sum(fn_map[k] for k in sel)),
            }
    separated = any(c["fn"] == 0 or c["fn"] == c["n"] for c in cells.values())

    return {
        "terms": ["const", "is_spade", "low_pt", "is_spade:low_pt"],
        "coefs": [float(v) for v in model.params],
        "interaction_coef": float(model.params[3]),
        "interaction_odds_ratio": float(np.exp(model.params[3])),
        "p_value": float(model.pvalues[3]),
        "cells": cells,
        "separated": bool(separated),
        "note": (
            "positive interaction => SPADE's FN rate degrades more than the "
            "non-PT baseline on low-PT scams"
            + (
                "; SEPARATED: an empty FN cell makes this estimate unreliable"
                if separated
                else ""
            )
        ),
    }


def render_markdown(summary: Dict[str, Any], segments: Sequence[Tuple[str, int, int]]) -> str:
    lines: List[str] = []
    lines.append(f"# FNR by PT count -- {summary['dataset_label']}")
    lines.append("")
    lines.append(f"- Results dir: `{summary['results_dir']}`")
    lines.append(f"- PT count source: **{summary['pt_source']}** -- {summary['pt_count_note']}")
    lines.append(f"- Scam messages analysed: {summary['n_scam_rows']}")
    lines.append(f"- Low-PT segment: PT count <= {summary['low_pt_threshold']}")
    if summary["pt_source"] in ("teacher", "model", "self"):
        circular = (
            "its own"
            if summary["pt_source"] == "self"
            else f"`{summary.get('pt_count_model') or 'the teacher'}`'s"
        )
        lines.append("")
        lines.append(
            f"> **Read with care.** Bands come from an LLM's PT extraction, not from "
            f"human annotation. For any detector segmented by {circular} extraction, "
            "the band and the verdict are produced by the same forward pass, so an "
            "elevated low-PT FNR is partly definitional rather than evidence that PT "
            "reliance causes misses. The interpretable contrast is whether detectors "
            "that never see the PT taxonomy degrade in the *same* band."
        )
    if summary.get("models_skipped_no_pt_output"):
        lines.append("")
        lines.append(
            "Detectors with no PT output, excluded from this split: "
            + ", ".join(summary["models_skipped_no_pt_output"])
        )
    lines.append("")

    seg_labels = [s[0] for s in segments]
    header = (
        "| Detector | Uses PTs | "
        + " | ".join(f"PT={l}" for l in seg_labels)
        + " | All scams | FPR (benign) |"
    )
    sep = "|---" * (len(seg_labels) + 4) + "|"
    lines.append("## False negative rate (scam messages only)")
    lines.append("")
    lines.append(
        "FNR is only interpretable next to FPR: a detector that flags almost "
        "everything reaches FNR ~ 0 by refusing to say 'benign'."
    )
    lines.append("")
    lines.append(header)
    lines.append(sep)
    for name, entry in summary["models"].items():
        cells = []
        for label in seg_labels:
            stats = entry["fn_table"]["per_segment"][label]
            cells.append(
                f"{stats['fnr']:.3f} ({stats['fn']}/{stats['n']})" if stats["n"] else "-"
            )
        overall = entry["fn_table"]["overall"]
        op = entry["operating_point"]
        lines.append(
            f"| {name} | {'yes' if entry['uses_pt'] else 'no'} | "
            + " | ".join(cells)
            + f" | {overall['fnr']:.3f} ({overall['fn']}/{overall['n']}) "
            + f"| {op['fpr']:.3f} ({op['false_positives']}/{op['benign_rows']}) |"
        )
    lines.append("")

    lines.append("## TPR and FPR within each PT band")
    lines.append("")
    lines.append(
        "Scams and benign messages are binned by their own PT count, so both "
        "rates are read off the same band. A detector that decided by PT count "
        "alone would show TPR collapsing and FPR near zero in the low-PT band; "
        "a TPR that holds up there means the decision rests on something else."
    )
    lines.append("")
    lines.append("| Detector | " + " | ".join(f"PT={l}" for l in seg_labels) + " | overall |")
    lines.append("|---" * (len(seg_labels) + 2) + "|")
    for name, entry in summary["models"].items():
        cells = []
        for label in seg_labels:
            stats = entry["fn_table"]["per_segment"][label]
            if not stats["n"] or not stats["n_benign"]:
                cells.append("-")
            else:
                cells.append(f"{stats['tpr']:.2f} / {stats['fpr']:.2f}")
        overall = entry["fn_table"]["overall"]
        lines.append(
            f"| {name} | " + " | ".join(cells)
            + f" | {overall['tpr']:.2f} / {overall['fpr']:.2f} |"
        )
    lines.append("")
    lines.append("(cells show TPR / FPR)")
    lines.append("")

    lines.append("## Within-model trend: is FN concentrated at low PT counts?")
    lines.append("")
    thr = summary["low_pt_threshold"]
    lines.append(
        f"| Detector | FNR low (PT<={thr}) | FNR high | Fisher OR low/high | Fisher p "
        "| logistic slope | p | FPR low | FPR high |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, entry in summary["models"].items():
        t = entry["trend"]
        lh = entry["low_vs_high"]
        slope = "-" if t.get("slope") is None else f"{t['slope']:+.3f}"
        slope_p = "-" if t.get("p_value") is None else f"{t['p_value']:.4f}"
        odds = lh["odds_ratio_low_over_high"]
        odds_s = "inf" if not np.isfinite(odds) else f"{odds:.2f}"
        lines.append(
            f"| {name} | {lh['low_fnr']:.3f} ({lh['low_fn']}/{lh['low_n']}) | "
            f"{lh['high_fnr']:.3f} ({lh['high_fn']}/{lh['high_n']}) | {odds_s} | "
            f"{lh['p_value']:.4f} | {slope} | {slope_p} | "
            f"{lh['low_fpr']:.3f} ({lh['low_fp']}/{lh['low_benign_n']}) | "
            f"{lh['high_fpr']:.3f} ({lh['high_fp']}/{lh['high_benign_n']}) |"
        )
    lines.append("")
    lines.append(
        f"FNR/FPR low and high pool the PT bands either side of the threshold "
        f"(low: {summary['models'][next(iter(summary['models']))]['low_vs_high']['low_n']} scams / "
        f"{summary['models'][next(iter(summary['models']))]['low_vs_high']['low_benign_n']} benign)."
    )
    lines.append("")

    if summary.get("paired_tests"):
        lines.append(
            f"## SPADE vs. non-PT baselines on low-PT scams (PT <= {summary['low_pt_threshold']})"
        )
        lines.append("")
        lines.append(
            "| SPADE | Baseline | n | SPADE-only misses | baseline-only misses | McNemar p | DiD interaction | DiD p |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for test in summary["paired_tests"]:
            m = test["mcnemar_low_pt"]
            d = test["did"]
            if d.get("interaction_coef") is None or d.get("separated"):
                did_coef, did_p = "n/a (separated)", "-"
            else:
                did_coef = f"{d['interaction_coef']:+.3f}"
                did_p = f"{d['p_value']:.4f}"
            lines.append(
                f"| {test['spade']} | {test['baseline']} | {m['n_pairs']} | "
                f"{m['only_a_misses']} | {m['only_b_misses']} | {m['p_value']:.4f} | "
                f"{did_coef} | {did_p} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def plot_fnr(summary: Dict[str, Any], segments: Sequence[Tuple[str, int, int]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import config.viz_config as viz_config

    # constrained_layout off: this figure places its own axes with tight_layout()
    viz_config.set_paper_style(constrained_layout=False)

    seg_labels = [s[0] for s in segments]
    x = np.arange(len(seg_labels))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for name, entry in summary["models"].items():
        ys, los, his = [], [], []
        for label in seg_labels:
            stats = entry["fn_table"]["per_segment"][label]
            if stats["n"] == 0:
                ys.append(np.nan)
                los.append(np.nan)
                his.append(np.nan)
            else:
                ys.append(stats["fnr"])
                # clamp: Wilson bounds can land a hair past the point estimate
                # at p = 0 or p = 1 through floating point.
                los.append(max(0.0, stats["fnr"] - stats["fnr_ci95"][0]))
                his.append(max(0.0, stats["fnr_ci95"][1] - stats["fnr"]))
        style = "-o" if entry["uses_pt"] else "--s"
        ax.errorbar(
            x,
            ys,
            yerr=[los, his],
            fmt=style,
            capsize=3,
            linewidth=1.6,
            markersize=5,
            label=viz_config.format_brand_label(name),
            alpha=0.9,
        )

    counts = summary["segment_counts"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={counts.get(l, 0)})" for l in seg_labels])
    ax.set_xlabel("Number of PTs in the scam message")
    ax.set_ylabel("False negative rate")
    ax.set_title(f"FNR by PT count -- {summary['dataset_label']} ({summary['pt_source']} PT labels)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3, linestyle=":")
    legend = ax.legend(fontsize=7, ncol=2)
    viz_config.style_brand_texts(legend.get_texts())
    fig.tight_layout()
    viz_config.save_fig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="False negative rate of detectors segmented by PT count."
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--dataset-label", default="PsyScam")
    parser.add_argument(
        "--pt-source",
        choices=["gt", "teacher", "model", "self"],
        default="gt",
        help=(
            "Where PT counts come from. 'gt': PsyScam human annotations (independent "
            "of any model -- the unbiased split). 'teacher': gpt-oss-120b's extraction. "
            "'model': one named detector's own extraction, applied as the band "
            "definition for every detector in the table. 'self': each PT-capable "
            "detector is segmented by its own extraction (diagnostic of that model's "
            "internal rule; rows are NOT comparable across models)."
        ),
    )
    parser.add_argument("--gt-pt-file", default=DEFAULT_GT_PT_FILE)
    parser.add_argument("--teacher-name", default=DEFAULT_TEACHER_NAME)
    parser.add_argument(
        "--pt-count-model",
        default="student-after-fine-tuning-ID (qwen3:1.7b)",
        help="Model whose PT extraction defines the bands when --pt-source model.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="id",
        help="Curated model list: 'id' for the PsyScam ID run, 'loo' for leave-one-out runs.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Model names as they appear in the eval config. Overrides --preset.",
    )
    parser.add_argument(
        "--pt-models",
        nargs="*",
        default=None,
        help="Subset of --models that use the PT taxonomy (only needed with --models).",
    )
    parser.add_argument("--low-pt-threshold", type=int, default=DEFAULT_LOW_PT_THRESHOLD)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"fn_by_pt_count_{args.dataset_label.lower()}_{args.pt_source}"

    if args.models:
        pt_models = set(args.pt_models or [])
        model_specs = [(m, m, m in pt_models) for m in args.models]
    else:
        model_specs = PRESETS[args.preset]

    # --- PT counts -------------------------------------------------------
    unparseable_pt_rows = 0
    shared_pt_counts: Dict[int, int] = {}
    if args.pt_source == "gt":
        shared_pt_counts = load_gt_pt_counts(Path(args.gt_pt_file))
        pt_count_note = f"PsyScam ground-truth annotations from {args.gt_pt_file}"
    elif args.pt_source in ("teacher", "model"):
        source_name = (
            args.teacher_name if args.pt_source == "teacher" else args.pt_count_model
        )
        source_path = results_dir / get_model_output_filename(source_name)
        if not source_path.exists():
            raise FileNotFoundError(f"PT-count source results not found: {source_path}")
        shared_pt_counts, unparseable_pt_rows = load_model_pt_counts(source_path)
        pt_count_note = f"PT extraction by '{source_name}' ({source_path})"
    else:  # self
        pt_count_note = (
            "each detector segmented by its own PT extraction -- bands differ per "
            "row, so rows are not comparable across detectors"
        )

    # --- per-model FN indicators ----------------------------------------
    models_summary: Dict[str, Any] = {}
    fn_by_model: Dict[str, Dict[int, int]] = {}
    scam_keys_by_model: Dict[str, List[int]] = {}
    missing_models: List[str] = []

    pt_counts_by_model: Dict[str, Dict[int, int]] = {}
    skipped_self: List[str] = []

    for display_name, model_name, uses_pt in model_specs:
        path = results_dir / get_model_output_filename(model_name)
        if not path.exists():
            missing_models.append(f"{display_name} -> {path.name}")
            continue

        if args.pt_source == "self":
            if not uses_pt:
                skipped_self.append(display_name)
                continue
            pt_counts, self_unparseable = load_model_pt_counts(path)
            unparseable_pt_rows += self_unparseable
            if not pt_counts:
                skipped_self.append(display_name)
                continue
        else:
            pt_counts = shared_pt_counts
        pt_counts_by_model[display_name] = pt_counts

        preds: Dict[int, int] = {}
        benign_preds: Dict[int, int] = {}
        for row in load_jsonl(path):
            if int(row["ground_truth"]) == 1:
                preds[int(row["sample_idx"])] = int(row["prediction"])
            else:
                benign_preds[int(row["sample_idx"])] = int(row["prediction"])
        benign_total = len(benign_preds)
        benign_flagged = sum(benign_preds.values())

        keys = [k for k in preds if k in pt_counts]
        fn_by_model[display_name] = {k: int(preds[k] == 0) for k in keys}
        scam_keys_by_model[display_name] = keys

        fn_table = build_fn_table(
            {k: preds[k] for k in keys}, benign_preds, pt_counts, DEFAULT_SEGMENTS
        )
        trend = logistic_trend(
            [pt_counts[k] for k in keys], [fn_by_model[display_name][k] for k in keys]
        )
        models_summary[display_name] = {
            "model_name": model_name,
            "uses_pt": uses_pt,
            # Operating point: a detector that flags everything trivially has
            # FNR ~ 0, so segment FNRs are only comparable alongside its FPR.
            "operating_point": {
                "benign_rows": benign_total,
                "false_positives": benign_flagged,
                "fpr": (benign_flagged / benign_total) if benign_total else float("nan"),
            },
            "fn_table": fn_table,
            "trend": trend,
            "low_vs_high": fisher_low_vs_high(
                fn_by_model[display_name],
                benign_preds,
                pt_counts,
                keys,
                args.low_pt_threshold,
            ),
        }

    if not models_summary:
        raise RuntimeError(f"No model result files found under {results_dir}")

    # --- segment sizes ---------------------------------------------------
    reference_name, reference = next(iter(scam_keys_by_model.items()))
    segment_counts: Dict[str, int] = {label: 0 for label, _, _ in DEFAULT_SEGMENTS}
    for k in reference:
        label = segment_of(pt_counts_by_model[reference_name][k], DEFAULT_SEGMENTS)
        if label:
            segment_counts[label] += 1

    # --- paired SPADE vs non-PT comparisons ------------------------------
    # Only meaningful when one band definition applies to every detector.
    paired_tests: List[Dict[str, Any]] = []
    if args.pt_source != "self":
        spade_names = [n for n, e in models_summary.items() if e["uses_pt"]]
        baseline_names = [n for n, e in models_summary.items() if not e["uses_pt"]]
        for spade in spade_names:
            for baseline in baseline_names:
                shared = sorted(set(fn_by_model[spade]) & set(fn_by_model[baseline]))
                low_keys = [
                    k for k in shared if shared_pt_counts[k] <= args.low_pt_threshold
                ]
                if not low_keys:
                    continue
                paired_tests.append(
                    {
                        "spade": spade,
                        "baseline": baseline,
                        "mcnemar_low_pt": mcnemar_paired(
                            fn_by_model[spade], fn_by_model[baseline], low_keys
                        ),
                        "did": did_interaction(
                            fn_by_model[spade],
                            fn_by_model[baseline],
                            shared_pt_counts,
                            shared,
                            args.low_pt_threshold,
                        ),
                    }
                )

    summary = {
        "results_dir": str(results_dir),
        "dataset_label": args.dataset_label,
        "pt_source": args.pt_source,
        "pt_count_note": pt_count_note,
        "pt_count_model": (
            args.pt_count_model if args.pt_source == "model" else None
        ),
        "rows_with_unparseable_pt_output": unparseable_pt_rows,
        "low_pt_threshold": args.low_pt_threshold,
        "segments": [{"label": l, "min": lo, "max": hi} for l, lo, hi in DEFAULT_SEGMENTS],
        "segment_counts": segment_counts,
        "segment_counts_reference_model": reference_name,
        "n_scam_rows": len(reference),
        "missing_model_files": missing_models,
        "models_skipped_no_pt_output": skipped_self,
        "models": models_summary,
        "paired_tests": paired_tests,
    }

    json_path = output_dir / f"{prefix}.json"
    fig_path = output_dir / f"{prefix}.pdf"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    plot_fnr(summary, DEFAULT_SEGMENTS, fig_path)

    # The tables go to stdout only; every number in them is also in the JSON.
    print(render_markdown(summary, DEFAULT_SEGMENTS))
    if missing_models:
        print("Missing model files (skipped):")
        for m in missing_models:
            print(f"  - {m}")
    print(f"Saved: {json_path}")
    print(f"Saved: {fig_path}")


if __name__ == "__main__":
    main()
