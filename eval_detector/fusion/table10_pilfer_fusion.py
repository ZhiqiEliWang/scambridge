"""Table 10 (ScamBridge and PILFER on email), appendix Tables 17-19, complementarity and email corpus statistics,
computed with eval_detector.fusion.run_spectrum from the email corpus, per-email ScamBridge scores and Phishpedia brand
reads.

    python -m eval_detector.fusion.table10_pilfer_fusion [--scores S --scores-src rerun] [--brands B --brands-src rerun]
"""
import argparse
import collections
import json
from pathlib import Path

import pandas as pd

from eval_detector.model_outputs import dec
from eval_detector.fusion.metrics import evaluate_arm
from eval_detector.fusion.run_spectrum import duplicate_groups, load_email, table_a, table_b

SAVED = "results/evals/email_fusion"
METRICS = ("pr_auc", "f1", "precision", "recall", "recall_at_1pct_fpr")
# (row, run_spectrum arm); the raw ScamBridge labels are hard decisions, so they have no PR-AUC or R@1%
TABLE10 = [("PILFER", "PILFER (8/10)"), ("ScamBridge (raw)", "raw"), ("ScamBridge (cal.)", "SPADE content"),
           ("Mean ensemble", "avg(PILFER,SPADE)"), ("Fusion", "fusion(PILFER+SPADE)")]
TABLE18 = [("Phishpedia-based", "Phishpedia"), ("ScamBridge (cal.)", "SPADE content"),
           ("Fusion", "fusion(Phishpedia+SPADE)")]
STRATA = ("easy_ham", "hard_ham", "phishing")
TABLE17_ARMS = ("PILFER (8/10)", "SPADE content", "avg(PILFER,SPADE)", "fusion(PILFER+SPADE)")


def pct(x):
    return f"{100 * x:.1f}%"


def pct0(x):
    return f"{100 * x:.0f}%"


def metric_table(title, rows, arms):
    print(f"\n{title}")
    print(f"{'Method':<19}" + "".join(f"{h:<8}" for h in ("PR-AUC", "F1", "Prec.", "Rec.", "R@1%")))
    for name, arm in rows:
        m = arms[arm]
        cells = ["---" if arm == "raw" and k in ("pr_auc", "recall_at_1pct_fpr") else dec(m[k]) for k in METRICS]
        print(f"{name:<19}" + "".join(f"{c:<8}" for c in cells))


def stat(label, value, fmt):
    print(f"  {label:<62}{fmt(value) if callable(fmt) else format(value, fmt):>8}")


def corpus_stats(corpus_path):
    c = pd.DataFrame([json.loads(l) for l in open(corpus_path)])
    by = c.groupby("source")
    groups = collections.Counter(duplicate_groups(c.loc[c.source == "phishing", "text"].tolist()))
    in_cluster = sum(n for n in groups.values() if n > 1) / sum(groups.values())
    return len(c), by.pilfer_html_email.mean(), by.pilfer_n_links.mean(), in_cluster, max(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=f"{SAVED}/email_corpus.jsonl")
    ap.add_argument("--scores", default=f"{SAVED}/email_scores.jsonl", help="ScamBridge per-email outputs")
    ap.add_argument("--scores-src", default="saved")
    ap.add_argument("--brands", default=f"{SAVED}/phishpedia_brands.jsonl", help="gpt-oss-120b brand reads")
    ap.add_argument("--brands-src", default="saved")
    ap.add_argument("--kb", default="data/phishpedia/domain_map.json", help="Phishpedia's brand -> domain list")
    ap.add_argument("--out", help="also write run_spectrum's full summary here as JSON")
    args = ap.parse_args()

    df = load_email(Path(args.corpus), Path(args.scores), Path(args.brands), Path(args.kb))
    a, b = table_a(df), table_b()
    arms = dict(a["arms"], raw=evaluate_arm(df.y.to_numpy(), df.spade_label.to_numpy()).as_dict())
    n = a["n"]
    print(f"ScamBridge scores: {args.scores} ({args.scores_src}); {n} of {sum(1 for _ in open(args.corpus))} emails "
          f"scored ({df.source.value_counts().to_dict()})")
    print(f"Phishpedia brand reads: {args.brands} ({args.brands_src})")

    metric_table("Table 10: ScamBridge and PILFER on email", TABLE10, arms)

    print("\nTable 17: flagged-scam rate by source at threshold 0.5 (ham: false positives; phishing: recall)")
    print(f"{'Stratum':<10}{'n':<6}" + "".join(f"{h:<12}" for h in ("PILFER", "ScamBridge", "Avg.", "Fusion")))
    for src in STRATA:
        d = a["fp_by_stratum"].get(src)
        if d is None:  # a --limit subset can miss the 250 hard_ham emails
            print(f"{src:<10}no {src} email scored")
            continue
        print(f"{src:<10}{d['n']:<6}" + "".join(f"{pct(d[arm]):<12}" for arm in TABLE17_ARMS))

    metric_table("Table 18: ScamBridge and a Phishpedia-based checker on email", TABLE18, arms)

    print("\nTable 19: availability of PILFER inputs outside email")
    print(f"{'Corpus':<11}{'n':<6}" + "".join(f"{h:<8}" for h in ("Link", "HTML", "<a>", "All 8")))
    for r in b:
        print(f"{r['corpus']:<11}{r['n']:<6}"
              + "".join(f"{pct(r[k]):<8}" for k in ("has_link", "has_html", "has_anchor", "pilfer_defined")))

    c, cp = a["complementarity"], a["phishpedia"]["complementarity"]
    print("\nComplementarity and email corpus statistics")
    stat("PILFER minus ScamBridge (cal.) PR-AUC",
         arms["PILFER (8/10)"]["pr_auc"] - arms["SPADE content"]["pr_auc"], ".2f")
    stat("ScamBridge correct on PILFER's misses",
         c["content_only_correct"] / (c["content_only_correct"] + c["neither_correct"]), pct0)
    for key, label in (("both_correct", "both"), ("content_only_correct", "only ScamBridge"),
                       ("traditional_only_correct", "only PILFER"), ("neither_correct", "neither")):
        stat(f"PILFER complementarity: {label} correct", c[key] / n, pct)
    stat("PILFER complementarity: messages only ScamBridge gets right", c["content_only_correct"], ".0f")
    stat("emails scored successfully", n, ".0f")
    for key, label in (("both_correct", "both"), ("content_only_correct", "only ScamBridge"),
                       ("traditional_only_correct", "only Phishpedia")):
        stat(f"Phishpedia complementarity: {label} correct", cp[key] / n, pct)

    total, html, links, in_cluster, biggest = corpus_stats(args.corpus)
    stat("messages in the corpus", total, ".0f")
    stat("hard_ham that is HTML", html["hard_ham"], pct0)
    stat("phishing that is HTML", html["phishing"], pct0)
    stat("links per hard_ham message", links["hard_ham"], ".0f")
    stat("links per phishing message", links["phishing"], ".1f")
    stat("Nazario messages sharing a 400-char prefix with another", in_cluster, pct)
    stat("largest near-duplicate cluster", biggest, ".0f")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"table_a": a, "table_b": b, "raw": arms["raw"]}, indent=2))


if __name__ == "__main__":
    main()
