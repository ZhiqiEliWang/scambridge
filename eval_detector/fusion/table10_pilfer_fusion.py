"""Tables 10, 17 and 18 and the feature availability analysis in Appendix H.

    python -m eval_detector.fusion.table10_pilfer_fusion [--scores S] [--brands B]
"""
import argparse
import json
from pathlib import Path

from eval_detector.model_outputs import dec
from eval_detector.fusion.metrics import evaluate_arm
from eval_detector.fusion.run_spectrum import load_email, table_a, table_b

SAVED = "results/evals/email_fusion"
METRICS = ("pr_auc", "f1", "precision", "recall", "recall_at_1pct_fpr")
# (row, run_spectrum arm); the raw ScamBridge labels are hard decisions, so they have no PR-AUC or R@1%
TABLE10 = [("PILFER", "PILFER (8/10)"), ("ScamBridge (raw)", "raw"), ("ScamBridge (cal.)", "ScamBridge content"),
           ("Mean ensemble", "avg(PILFER,ScamBridge)"), ("Fusion", "fusion(PILFER+ScamBridge)")]
TABLE18 = [("Phishpedia-based", "Phishpedia"), ("ScamBridge (cal.)", "ScamBridge content"),
           ("Fusion", "fusion(Phishpedia+ScamBridge)")]
STRATA = ("easy_ham", "hard_ham", "phishing")
TABLE17_ARMS = ("PILFER (8/10)", "ScamBridge content", "avg(PILFER,ScamBridge)", "fusion(PILFER+ScamBridge)")


def pct(x):
    return f"{100 * x:.1f}%"


def metric_table(title, rows, arms):
    print(f"\n{title}")
    print(f"{'Method':<19}" + "".join(f"{h:<8}" for h in ("PR-AUC", "F1", "Prec.", "Rec.", "R@1%")))
    for name, arm in rows:
        m = arms[arm]
        cells = ["---" if arm == "raw" and k in ("pr_auc", "recall_at_1pct_fpr") else dec(m[k]) for k in METRICS]
        print(f"{name:<19}" + "".join(f"{c:<8}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=f"{SAVED}/email_corpus.jsonl")
    ap.add_argument("--scores", default=f"{SAVED}/email_scores.jsonl", help="ScamBridge per-email outputs")
    ap.add_argument("--brands", default=f"{SAVED}/phishpedia_brands.jsonl", help="gpt-oss-120b brand reads")
    ap.add_argument("--kb", default="data/phishpedia/domain_map.json", help="Phishpedia's brand -> domain list")
    ap.add_argument("--out", help="also write the table results as JSON")
    args = ap.parse_args()

    df = load_email(Path(args.corpus), Path(args.scores), Path(args.brands), Path(args.kb))
    a, b = table_a(df, include_complementarity=False), table_b()
    arms = dict(a["arms"], raw=evaluate_arm(df.y.to_numpy(), df.scambridge_label.to_numpy()).as_dict())
    n = a["n"]
    print(f"ScamBridge scores: {args.scores}; {n} of {sum(1 for _ in open(args.corpus))} emails "
          f"scored ({df.source.value_counts().to_dict()})")
    print(f"Phishpedia brand reads: {args.brands}")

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

    print("\nAppendix H: Feature availability outside email")
    print(f"{'Corpus':<11}{'n':<6}" + "".join(f"{h:<8}" for h in ("Link", "HTML", "<a>", "All 8")))
    for r in b:
        print(f"{r['corpus']:<11}{r['n']:<6}"
              + "".join(f"{pct(r[k]):<8}" for k in ("has_link", "has_html", "has_anchor", "pilfer_defined")))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"table_a": a, "table_b": b, "raw": arms["raw"]}, indent=2))


if __name__ == "__main__":
    main()
