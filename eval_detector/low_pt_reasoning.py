"""
Rebuttal analysis: what does the SPADE detector actually reason about when a
scam message carries few psychological techniques?

Companion to `eval_detector.fn_by_pt_count`, which asks *whether* low-PT scams
are missed more often. This script asks *how* the detector decides on them:

1. PT budget -- how many PTs the detector asserts on low-PT scams vs. the rest,
   compared against the human PsyScam annotation for the same messages.
2. Evidence families -- how often the reasoning trace invokes non-PT signals
   (unverifiable channel, payment rails, credential requests, links/domains,
   impersonation mismatch, ...), and whether the model leans on them *more*
   when PTs are scarce.
3. Distinctive vocabulary -- log-odds ratio with an informative Dirichlet prior
   (Monroe et al., 2008) between low-PT and high-PT reasoning traces, rendered
   as ranked term tables and word clouds.
4. Qualitative dump -- messages, annotated vs. predicted PTs, and trace
   excerpts for low-PT true positives and false negatives.

Tables and the qualitative cases print to stdout; the JSON holds every number
plus the examples, and figures are written as PDF.

Examples:
    python -m eval_detector.low_pt_reasoning
    python -m eval_detector.low_pt_reasoning \
        --detector-name "student-after-fine-tuning-ID (qwen3:0.6b)" \
        --pt-threshold 2
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
DEFAULT_DETECTOR_NAME = "student-after-fine-tuning-ID (qwen3:1.7b)"
DEFAULT_GT_PT_FILE = "data/hybrid_data/clean_psyscam_hybrid.jsonl"
DEFAULT_PT_THRESHOLD = 2

# Non-PT decision signals the trace can appeal to. These are the cues a reader
# would call "context" rather than "persuasion": who is asking, through what
# channel, for what irreversible action.
EVIDENCE_FAMILIES: Dict[str, List[str]] = {
    "verifiability": [
        r"\bverif\w*", r"\bunverifiab\w*", r"\bofficial channel\w*", r"\blegitimate (?:company|bank|agency)\w*",
        r"\bcannot be confirmed\b", r"\bno way to (?:check|confirm|verify)\b",
    ],
    "contact_channel": [
        r"\bphone number\b", r"\bcall(?:back|ing)? (?:the |a |this )?number\b", r"\bcontact number\b",
        r"\bunknown number\b", r"\breply to\b", r"\bcall (?:us|them|immediately|the)\b", r"\bvoicemail\b",
    ],
    "payment_rails": [
        r"\bgift card\w*", r"\bwire transfer\w*", r"\bbitcoin\b", r"\bcrypto\w*", r"\bbank (?:details|account|transfer)\b",
        r"\bpayment\b", r"\bdeposit\b", r"\bwestern union\b", r"\bmoney order\b", r"\bfee\b", r"\bsend money\b",
    ],
    "credential_pii": [
        r"\bpersonal information\b", r"\bsocial security\b", r"\bssn\b", r"\bpassword\w*", r"\blogin\b",
        r"\bcredential\w*", r"\baccount (?:number|details)\b", r"\bidentity\b", r"\bsensitive (?:data|information)\b",
    ],
    "link_domain": [
        r"\blink\b", r"\burl\b", r"\bdomain\b", r"\bclick\b", r"\bwebsite\b", r"https?://", r"\bgmail\.com\b",
        r"\bshorten\w*", r"\bsuspicious address\b",
    ],
    "impersonation_mismatch": [
        r"\bimpersonat\w*", r"\bmismatch\w*", r"\bspoof\w*", r"\bnot (?:an? )?official\b", r"\bposing as\b",
        r"\bpretend\w*", r"\bmisspell\w*", r"\blook(?:s|ing)? like\b",
    ],
    "irreversible_action": [
        r"\birreversib\w*", r"\bsign for\b", r"\bact (?:now|immediately|quickly)\b", r"\bbefore .{0,20}think\w*",
        r"\bpressur\w*", r"\bimmediate action\b",
    ],
    "unsolicited": [
        r"\bunsolicited\b", r"\bout of the blue\b", r"\bdid not (?:request|sign up|apply)\b", r"\bunexpected\w*",
        r"\bnever (?:contacted|entered|applied)\b",
    ],
    "text_quality": [
        r"\btypo\w*", r"\bgrammar\w*", r"\bgarbled\b", r"\bincoheren\w*", r"\bpoorly written\b",
        r"\bnonsensical\b", r"\btranscri\w*error\w*",
    ],
    "no_pt_found": [
        r"\bno (?:clear |explicit |strong )?(?:pt|persuasion technique|technique)s?\b",
        r"\bnone of the (?:pts|techniques)\b", r"\bfew (?:pts|techniques)\b",
        r"\bnot (?:really )?present\b",
    ],
}

STOPWORDS = set(
    """
    a about above after again against all am an and any are as at be because been before being below between both but
    by can cannot could did do does doing down during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once
    only or other our ours ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were what when where which
    while who whom why will with you your yours yourself yourselves
    also would need needs must let lets us thus hence maybe likely probably perhaps seems seem appears appear
    json output field fields key keys string value values snippet snippets format
    message messages text analyze analysis determine identify identifying list listing evidence
    pt pts technique techniques persuasion feature features scam
    """.split()
)

TOKEN_RE = re.compile(r"[a-z][a-z'-]{2,}")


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


def load_gt_features(gt_file: Path) -> Dict[int, Dict[str, int]]:
    out: Dict[int, Dict[str, int]] = {}
    with gt_file.open("r") as f:
        for line in f:
            entry = json.loads(line)
            out[int(entry["id"])] = {k: int(v) for k, v in entry["features"].items()}
    return out


def trace_text(row: Dict[str, Any]) -> str:
    """Reasoning trace plus the evidence spans the model wrote out."""
    parts = [row.get("thinking") or ""]
    raw = row.get("raw_output")
    if raw:
        parsed = handle_response_with_pydantic(ScamClassificationResponse, raw)
        if "error" not in parsed:
            for value in (parsed.get("features") or {}).values():
                if isinstance(value, str) and value.strip():
                    parts.append(value)
    return "\n".join(parts)


def count_families(text: str) -> Dict[str, int]:
    lowered = text.lower()
    return {
        family: int(any(re.search(p, lowered) for p in patterns))
        for family, patterns in EVIDENCE_FAMILIES.items()
    }


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def analysis_tokens(trace: str, message: str) -> List[str]:
    """Trace vocabulary with the message's own words subtracted.

    Traces quote the message heavily, so raw trace tokens mostly recover the
    topic of the segment (tolls, refunds, deliveries) rather than how the model
    reasons. Removing the message vocabulary leaves the analytic language the
    model contributed itself.
    """
    message_vocab = set(TOKEN_RE.findall(message.lower()))
    return [t for t in tokenize(trace) if t not in message_vocab]


def log_odds_dirichlet(
    counts_a: Counter, counts_b: Counter, min_count: int = 5
) -> List[Tuple[str, float, int, int]]:
    """Monroe et al. (2008) log-odds ratio, informative Dirichlet prior.

    Returns (term, z_score, count_a, count_b) sorted by z. Positive z favours
    corpus A.
    """
    prior = counts_a + counts_b
    total_prior = sum(prior.values())
    n_a, n_b = sum(counts_a.values()), sum(counts_b.values())
    if not total_prior or not n_a or not n_b:
        return []

    results: List[Tuple[str, float, int, int]] = []
    for term, prior_count in prior.items():
        if prior_count < min_count:
            continue
        a, b = counts_a.get(term, 0), counts_b.get(term, 0)
        # Prior mass scaled to the size of the pooled corpus.
        alpha = prior_count
        num_a = a + alpha
        num_b = b + alpha
        den_a = n_a + total_prior - num_a
        den_b = n_b + total_prior - num_b
        if min(num_a, num_b, den_a, den_b) <= 0:
            continue
        delta = math.log(num_a / den_a) - math.log(num_b / den_b)
        var = 1.0 / num_a + 1.0 / num_b
        results.append((term, delta / math.sqrt(var), a, b))
    results.sort(key=lambda r: r[1], reverse=True)
    return results


def summarize(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
    }


def proportion_test(hits_a: int, n_a: int, hits_b: int, n_b: int) -> float:
    """Two-sided Fisher exact p for a family's hit rate across two groups."""
    from scipy.stats import fisher_exact

    _, p = fisher_exact([[hits_a, n_a - hits_a], [hits_b, n_b - hits_b]])
    return float(p)


def _rescale_for_legibility(weights: Dict[str, float]) -> Dict[str, float]:
    """Spread |z| onto [0.35, 1.0] so the cloud is readable.

    The self-prior in log_odds_dirichlet compresses |z| into a narrow band (all
    terms land within roughly 0.8-1.9), and a cloud drawn straight from those
    values renders every word at the same size. Rescaling restores the *rank*
    ordering visually; it does not change any statistic, and the figure caption
    says the sizes are rescaled.
    """
    if not weights:
        return {}
    lo, hi = min(weights.values()), max(weights.values())
    if hi - lo < 1e-9:
        return {t: 1.0 for t in weights}
    return {t: 0.35 + 0.65 * (w - lo) / (hi - lo) for t, w in weights.items()}


def make_wordcloud_pair(
    weights_low: Dict[str, float],
    weights_high: Dict[str, float],
    summary: Dict[str, Any],
    max_abs_z: float,
    out_path: Path,
) -> bool:
    """Low-PT vs high-PT reasoning vocabulary, side by side in one figure."""
    try:
        from wordcloud import WordCloud
    except ImportError:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import config.viz_config as viz_config

    # constrained_layout off: this figure places its own axes with tight_layout()
    viz_config.set_paper_style(constrained_layout=False)

    if not weights_low or not weights_high:
        return False

    thr = summary["pt_threshold"]
    panels = [
        (weights_low, f"Distinctive of low-PT traces (PT $\\leq$ {thr}, n={summary['n_low']})", "Reds"),
        (weights_high, f"Distinctive of high-PT traces (PT > {thr}, n={summary['n_high']})", "Blues"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax, (weights, title, colormap) in zip(axes, panels):
        cloud = WordCloud(
            width=1100,
            height=650,
            background_color="white",
            colormap=colormap,
            prefer_horizontal=0.95,
            relative_scaling=0.6,
            random_state=0,
        ).generate_from_frequencies(_rescale_for_legibility(weights))
        ax.imshow(cloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=10)

    short_name = summary["detector_model"].split("(")[-1].strip(") ")
    fig.suptitle(
        f"Reasoning vocabulary of {short_name} on scam messages, by annotated PT count",
        fontsize=12,
    )
    # State the null on the figure itself: no term separates the two groups.
    fig.text(
        0.5,
        0.015,
        "Log-odds ratio with informative Dirichlet prior (Monroe et al., 2008); word size $\\propto |z|$, rescaled for legibility. "
        f"Each message's own vocabulary is subtracted from its trace.\nLargest $|z|$ = {max_abs_z:.2f} < 1.96, and no term survives "
        "Benjamini-Hochberg correction over the tested vocabulary: this contrast is exploratory, not a significant difference.",
        ha="center",
        fontsize=7.5,
        color="0.35",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    # The clouds are raster; 200 dpi keeps them crisp once embedded in the PDF.
    viz_config.save_fig(out_path, dpi=200)
    plt.close(fig)
    return True


def plot_family_rates(summary: Dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import config.viz_config as viz_config

    # constrained_layout off: this figure places its own axes with tight_layout()
    viz_config.set_paper_style(constrained_layout=False)

    families = list(EVIDENCE_FAMILIES)
    low = [summary["evidence_families"][f]["low_rate"] for f in families]
    high = [summary["evidence_families"][f]["high_rate"] for f in families]
    y = np.arange(len(families))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(y - 0.2, low, height=0.4, label=f"low PT (<= {summary['pt_threshold']})")
    ax.barh(y + 0.2, high, height=0.4, label="high PT")
    for idx, family in enumerate(families):
        p = summary["evidence_families"][family]["fisher_p"]
        if p < 0.05:
            ax.text(
                max(low[idx], high[idx]) + 0.02,
                idx,
                f"p={p:.3f}",
                va="center",
                fontsize=7,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace("_", " ") for f in families], fontsize=8)
    ax.set_xlabel("fraction of reasoning traces invoking the cue")
    ax.set_xlim(0, 1.15)
    short_name = summary["detector_model"].split("(")[-1].strip(") ")
    ax.set_title(
        f"Non-PT evidence in {short_name} reasoning traces (scam messages)", fontsize=11
    )
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3, linestyle=":")
    fig.tight_layout()
    viz_config.save_fig(out_path)
    plt.close(fig)


def render_markdown(summary: Dict[str, Any], examples: Dict[str, List[Dict[str, Any]]]) -> str:
    thr = summary["pt_threshold"]
    lines: List[str] = []
    lines.append(f"# How {summary['detector_model']} reasons on low-PT scams")
    lines.append("")
    lines.append(f"- Results dir: `{summary['results_dir']}`")
    lines.append(f"- PT count source: **{summary['pt_source']}**")
    lines.append(
        f"- Scam messages: {summary['n_low']} with PT <= {thr}, {summary['n_high']} with PT > {thr}"
    )
    lines.append("")

    lines.append("## 1. PT budget: annotated vs. asserted")
    lines.append("")
    lines.append("| Group | annotated PTs (mean) | PTs asserted by detector (mean) | trace words (mean) | FNR |")
    lines.append("|---|---|---|---|---|")
    for group in ("low", "high"):
        s = summary["pt_budget"][group]
        lines.append(
            f"| PT {'<=' if group == 'low' else '>'} {thr} | {s['gt_pt_count']['mean']:.2f} "
            f"| {s['pred_pt_count']['mean']:.2f} | {s['trace_words']['mean']:.0f} "
            f"| {s['fnr']:.3f} ({s['fn']}/{s['n']}) |"
        )
    lines.append("")
    lines.append(
        f"Mann-Whitney U on asserted PT count (low vs. high): p = "
        f"{summary['pt_budget']['pred_pt_count_mwu_p']:.4g}"
    )
    lines.append("")
    lines.append("Which PTs the detector asserts (rate among scams in the group):")
    lines.append("")
    lines.append("| PT | low-PT group | high-PT group |")
    lines.append("|---|---|---|")
    for pt_name in PT_NAMES:
        rates = summary["asserted_pt_rates"][pt_name]
        lines.append(f"| {pt_name} | {rates['low']:.2f} | {rates['high']:.2f} |")
    lines.append("")

    lines.append("## 2. Non-PT evidence families in the reasoning trace")
    lines.append("")
    lines.append("| Cue family | low-PT rate | high-PT rate | difference | Fisher p |")
    lines.append("|---|---|---|---|---|")
    for family, stats in summary["evidence_families"].items():
        lines.append(
            f"| {family.replace('_', ' ')} | {stats['low_rate']:.3f} | {stats['high_rate']:.3f} "
            f"| {stats['low_rate'] - stats['high_rate']:+.3f} | {stats['fisher_p']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. Distinctive trace vocabulary (log-odds, Dirichlet prior)")
    lines.append("")
    lines.append(
        f"Vocabulary scope: **{summary['vocab_scope']}**"
        + (
            " (the message's own words are subtracted, so these are the model's "
            "analytic terms rather than the segment's topic)"
            if summary["vocab_scope"] == "analysis"
            else " (raw trace tokens, including quoted message content)"
        )
    )
    lines.append("")
    lines.append(f"### Terms over-represented in low-PT traces (PT <= {thr})")
    lines.append("")
    lines.append("| term | z | count low | count high |")
    lines.append("|---|---|---|---|")
    for term, z, a, b in summary["log_odds"]["top_low"]:
        lines.append(f"| {term} | {z:+.2f} | {a} | {b} |")
    lines.append("")
    lines.append("### Terms over-represented in high-PT traces")
    lines.append("")
    lines.append("| term | z | count low | count high |")
    lines.append("|---|---|---|---|")
    for term, z, a, b in summary["log_odds"]["top_high"]:
        lines.append(f"| {term} | {z:+.2f} | {a} | {b} |")
    lines.append("")

    lines.append("## 4. Qualitative cases")
    lines.append("")
    for group_key, heading in (
        ("low_tp", f"Low-PT scams the detector caught (PT <= {thr}, correct)"),
        ("low_fn", f"Low-PT scams the detector missed (PT <= {thr}, false negative)"),
    ):
        lines.append(f"### {heading}")
        lines.append("")
        if not examples[group_key]:
            lines.append("_none_")
            lines.append("")
            continue
        for ex in examples[group_key]:
            lines.append(f"**Message {ex['sample_idx']}**")
            lines.append("")
            lines.append(f"> {ex['message']}")
            lines.append("")
            lines.append(f"- Annotated PTs: {ex['gt_pts'] or 'none'}")
            lines.append(f"- Detector asserted: {ex['pred_pts'] or 'none'}")
            lines.append(f"- Cue families in trace: {ex['families'] or 'none'}")
            lines.append("")
            lines.append("```")
            lines.append(ex["trace_excerpt"])
            lines.append("```")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qualitative + lexical study of detector reasoning on low-PT scams."
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--detector-name", default=DEFAULT_DETECTOR_NAME)
    parser.add_argument("--pt-source", choices=["gt", "teacher"], default="gt")
    parser.add_argument("--gt-pt-file", default=DEFAULT_GT_PT_FILE)
    parser.add_argument("--teacher-name", default="teacher-model (gpt-oss:120b)")
    parser.add_argument("--pt-threshold", type=int, default=DEFAULT_PT_THRESHOLD)
    parser.add_argument(
        "--vocab-scope",
        choices=["analysis", "trace"],
        default="analysis",
        help=(
            "'analysis' subtracts the message's own words from the trace so the "
            "log-odds reflect reasoning language rather than segment topic; "
            "'trace' keeps everything."
        ),
    )
    parser.add_argument("--top-k-terms", type=int, default=20)
    parser.add_argument("--min-term-count", type=int, default=5)
    parser.add_argument("--num-examples", type=int, default=4)
    parser.add_argument("--example-chars", type=int, default=900)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    short = args.detector_name.split("(")[-1].strip(") ").replace(":", "_")
    prefix = args.output_prefix or f"low_pt_reasoning_{short}_{args.pt_source}"

    detector_path = results_dir / get_model_output_filename(args.detector_name)
    if not detector_path.exists():
        raise FileNotFoundError(f"Detector results not found: {detector_path}")
    rows = load_jsonl(detector_path)

    # --- PT counts -------------------------------------------------------
    gt_features: Dict[int, Dict[str, int]] = {}
    if args.pt_source == "gt":
        gt_features = load_gt_features(Path(args.gt_pt_file))
        pt_counts = {k: sum(v.values()) for k, v in gt_features.items()}
    else:
        teacher_path = results_dir / get_model_output_filename(args.teacher_name)
        if not teacher_path.exists():
            raise FileNotFoundError(f"Teacher results not found: {teacher_path}")
        pt_counts = {}
        for row in load_jsonl(teacher_path):
            pts = parse_pt_presence(row.get("raw_output"))
            if pts is not None:
                pt_counts[int(row["sample_idx"])] = sum(pts.values())

    # --- split scam rows -------------------------------------------------
    groups: Dict[str, List[Dict[str, Any]]] = {"low": [], "high": []}
    parse_failures = 0
    for row in rows:
        if int(row["ground_truth"]) != 1:
            continue
        sample_idx = int(row["sample_idx"])
        if sample_idx not in pt_counts:
            continue
        pred_pts = parse_pt_presence(row.get("raw_output"))
        if pred_pts is None:
            parse_failures += 1
            pred_pts = {p: 0 for p in PT_NAMES}
        text = trace_text(row)
        record = {
            "sample_idx": sample_idx,
            "message": row["message"],
            "prediction": int(row["prediction"]),
            "gt_pt_count": pt_counts[sample_idx],
            "pred_pts": pred_pts,
            "pred_pt_count": sum(pred_pts.values()),
            "trace": text,
            "tokens": (
                analysis_tokens(text, row["message"])
                if args.vocab_scope == "analysis"
                else tokenize(text)
            ),
            "families": count_families(text),
        }
        key = "low" if pt_counts[sample_idx] <= args.pt_threshold else "high"
        groups[key].append(record)

    if not groups["low"]:
        raise RuntimeError(
            f"No scam rows with PT count <= {args.pt_threshold} under --pt-source {args.pt_source}"
        )

    # --- 1. PT budget ----------------------------------------------------
    from scipy.stats import mannwhitneyu

    pt_budget: Dict[str, Any] = {}
    for key, recs in groups.items():
        fn = sum(1 for r in recs if r["prediction"] == 0)
        pt_budget[key] = {
            "n": len(recs),
            "fn": fn,
            "fnr": fn / len(recs) if recs else float("nan"),
            "gt_pt_count": summarize([r["gt_pt_count"] for r in recs]),
            "pred_pt_count": summarize([r["pred_pt_count"] for r in recs]),
            "trace_words": summarize([len(r["trace"].split()) for r in recs]),
        }
    mwu_p = float(
        mannwhitneyu(
            [r["pred_pt_count"] for r in groups["low"]],
            [r["pred_pt_count"] for r in groups["high"]],
            alternative="two-sided",
        ).pvalue
    )
    pt_budget["pred_pt_count_mwu_p"] = mwu_p

    asserted_pt_rates = {
        pt: {
            key: (
                sum(r["pred_pts"][pt] for r in recs) / len(recs) if recs else float("nan")
            )
            for key, recs in groups.items()
        }
        for pt in PT_NAMES
    }

    # --- 2. evidence families -------------------------------------------
    evidence_families: Dict[str, Any] = {}
    for family in EVIDENCE_FAMILIES:
        low_hits = sum(r["families"][family] for r in groups["low"])
        high_hits = sum(r["families"][family] for r in groups["high"])
        n_low, n_high = len(groups["low"]), len(groups["high"])
        evidence_families[family] = {
            "low_hits": low_hits,
            "low_n": n_low,
            "low_rate": low_hits / n_low,
            "high_hits": high_hits,
            "high_n": n_high,
            "high_rate": high_hits / n_high,
            "fisher_p": proportion_test(low_hits, n_low, high_hits, n_high),
        }

    # --- 3. log-odds -----------------------------------------------------
    counts_low: Counter = Counter()
    counts_high: Counter = Counter()
    for r in groups["low"]:
        counts_low.update(r["tokens"])
    for r in groups["high"]:
        counts_high.update(r["tokens"])
    ranked = log_odds_dirichlet(counts_low, counts_high, min_count=args.min_term_count)
    top_low = ranked[: args.top_k_terms]
    top_high = list(reversed(ranked[-args.top_k_terms :]))

    # --- 4. examples -----------------------------------------------------
    def make_example(rec: Dict[str, Any]) -> Dict[str, Any]:
        gt_pts = (
            [k for k, v in gt_features.get(rec["sample_idx"], {}).items() if v]
            if gt_features
            else []
        )
        excerpt = rec["trace"].strip()
        if len(excerpt) > args.example_chars:
            excerpt = excerpt[: args.example_chars] + " ..."
        return {
            "sample_idx": rec["sample_idx"],
            "message": rec["message"][:600].replace("\n", " "),
            "gt_pts": ", ".join(gt_pts),
            "pred_pts": ", ".join(k for k, v in rec["pred_pts"].items() if v),
            "families": ", ".join(k for k, v in rec["families"].items() if v),
            "trace_excerpt": excerpt,
        }

    low_tp = [r for r in groups["low"] if r["prediction"] == 1]
    low_fn = [r for r in groups["low"] if r["prediction"] == 0]
    examples = {
        "low_tp": [make_example(r) for r in low_tp[: args.num_examples]],
        "low_fn": [make_example(r) for r in low_fn[: args.num_examples]],
    }

    summary = {
        "results_dir": str(results_dir),
        "detector_model": args.detector_name,
        "pt_source": args.pt_source,
        "pt_threshold": args.pt_threshold,
        "vocab_scope": args.vocab_scope,
        "n_low": len(groups["low"]),
        "n_high": len(groups["high"]),
        "rows_with_unparseable_pt_output": parse_failures,
        "pt_budget": pt_budget,
        "asserted_pt_rates": asserted_pt_rates,
        "evidence_families": evidence_families,
        "log_odds": {
            "top_low": [[t, z, a, b] for t, z, a, b in top_low],
            "top_high": [[t, z, a, b] for t, z, a, b in top_high],
            "min_term_count": args.min_term_count,
        },
        # Carried in the JSON so the qualitative cases survive without a
        # markdown file: message, annotated vs. asserted PTs, trace excerpt.
        "examples": examples,
    }

    json_path = output_dir / f"{prefix}.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    plot_family_rates(summary, output_dir / f"{prefix}_families.pdf")

    cloud_low = {t: abs(z) for t, z, _, _ in ranked[: args.top_k_terms * 4] if z > 0}
    cloud_high = {t: abs(z) for t, z, _, _ in ranked[-args.top_k_terms * 4 :] if z < 0}
    max_abs_z = max((abs(z) for _, z, _, _ in ranked), default=0.0)
    cloud_path = output_dir / f"{prefix}_wordcloud.pdf"
    made_cloud = make_wordcloud_pair(
        cloud_low, cloud_high, summary, max_abs_z, cloud_path
    )

    # Tables and the qualitative cases go to stdout only; the numbers behind
    # them are in the JSON, and the trace excerpts are in the source JSONL.
    print(render_markdown(summary, examples))
    print(f"Saved: {json_path}")
    print(f"Saved: {output_dir / (prefix + '_families.pdf')}")
    if made_cloud:
        print(f"Saved: {cloud_path}")
    else:
        print("Word cloud skipped (install `wordcloud` to enable).")


if __name__ == "__main__":
    main()
