"""
The spectrum evaluation: PILFER in its home domain, SPADE as a second layer, and
what each covers outside that domain.

Three tables:

  A  PILFER's home turf (Nazario phishing + SpamAssassin ham). PILFER gets its
     best case -- 8 of its 10 original features on real HTML email, the setting
     it was designed and evaluated for. We ask what a content layer adds on top,
     and report the hard_ham stratum separately because that is legitimate HTML
     marketing mail where PILFER's strongest features all fire.

  B  Outside PILFER's domain (PsyScam, Romance, SmishX). Reports how often
     PILFER's features are even *defined*, which is the honest reason it cannot
     be run there -- not that it performs badly, but that its inputs are absent.

  C  Spectrum summary, including the explanation column PILFER structurally
     cannot fill.

Usage
-----
    python -m eval_detector.fusion.run_spectrum \
        --email-corpus email_corpus.jsonl --email-preds spade_email_full.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eval_detector.fusion.features import extract_urls
from eval_detector.fusion.late_fusion import (
    LateFusion,
    ProbabilityCalibrator,
    unweighted_average,
)
from eval_detector.fusion.metrics import (
    complementarity_table,
    evaluate_arm,
    paired_bootstrap_ci,
)
from eval_detector.fusion.phishpedia import ReferenceList, load_brands, phishpedia_flag
from eval_detector.fusion.pilfer import PILFER_FEATURES
from eval_detector.fusion.run_fusion import CORPORA, PT_KEYS, load_corpus

_HTMLISH = re.compile(r"<html\b|<body\b|<table\b|<a\s+href|<br\s*/?>|<div\b", re.I)


def load_email(corpus_path: Path, preds_path: Path, brands_path: Path | None = None,
               kb_path: Path | None = None) -> pd.DataFrame:
    corpus = {json.loads(l)["id"]: json.loads(l) for l in corpus_path.open()}
    reference = ReferenceList(kb_path) if brands_path else None
    brands = load_brands(brands_path) if brands_path else {}
    rows = []
    for line in preds_path.open():
        r = json.loads(line)
        if r.get("error"):
            continue
        c = corpus.get(r["sample_idx"])
        if c is None:
            continue
        try:
            feats = (json.loads(r.get("raw_output") or "{}") or {}).get("features", {}) or {}
        except (json.JSONDecodeError, TypeError):
            feats = {}
        rec = {
            "y": int(r["ground_truth"]),
            "source": c["source"],
            "spade_label": int(r.get("prediction", 0)),
            # retained for near-duplicate grouping, not used as a feature
            "text": str(r.get("message") or ""),
        }
        for k in PT_KEYS:
            rec[f"pt_{k}"] = int(bool(str(feats.get(k, "")).strip()))
        for k in PILFER_FEATURES:
            rec[k] = c.get(k, 0)
        if reference is not None:
            brand, domain = brands.get(r["sample_idx"], ("none", ""))
            rec["phishpedia"] = phishpedia_flag(reference, brand, domain, c.get("link_domains", []))
        rows.append(rec)
    return pd.DataFrame(rows)


def duplicate_groups(texts: list[str], prefix: int = 400) -> np.ndarray:
    """Cluster id by normalized message prefix.

    Phishing corpora are dominated by campaigns: 48.5% of the Nazario messages
    here share a normalized 400-character prefix with another message, in
    clusters of up to 35 near-identical copies. Splitting without grouping puts
    near-duplicates in train and test simultaneously and inflates every arm.
    """
    import hashlib

    return np.array([
        hashlib.md5(" ".join(t.lower().split())[:prefix].encode()).hexdigest()
        for t in texts
    ])


def oof(estimator, X, y, groups=None, n_splits=5, seed=0) -> np.ndarray:
    from sklearn.base import clone

    out = np.zeros(len(y))
    if groups is None:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(X, y)
    else:
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(X, y, groups=groups)
    for tr, te in folds:
        e = clone(estimator)
        e.fit(X.iloc[tr], y[tr])
        out[te] = e.predict_proba(X.iloc[te])[:, 1]
    return out


def table_a(df: pd.DataFrame, seed: int = 0) -> dict:
    y = df["y"].to_numpy()
    pilfer_X = df[list(PILFER_FEATURES)].astype(float)
    spade_X = df[[f"pt_{k}" for k in PT_KEYS] + ["spade_label"]].astype(float)
    groups = duplicate_groups(df["text"].tolist())

    p_pilfer_raw = oof(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1),
        pilfer_X, y, groups, seed=seed)
    p_spade_raw = oof(
        Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
        spade_X, y, groups, seed=seed)

    # channel-specific arms, each calibrated and fused with the content arm the same way
    traditional = {"PILFER (8/10)": ("PILFER", p_pilfer_raw)}
    if "phishpedia" in df:  # Phishpedia's reference-based flag is already a decision; calibration maps it to a rate
        traditional["Phishpedia"] = ("Phishpedia", df["phishpedia"].to_numpy(float))

    names = ["logit_content", "logit_traditional"]
    p_spade = np.zeros(len(y))
    p_trad = {k: np.zeros(len(y)) for k in traditional}
    p_fusion = {k: np.zeros(len(y)) for k in traditional}
    coefs = {k: [] for k in traditional}
    # Outer partition is decorrelated from the inner one (seed + 1). With the
    # same seed, StratifiedKFold returns the identical partition, so the
    # calibrator and fusion weights for fold k would be fit on scores produced
    # by models that had seen fold k.
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1)
    for tr, te in outer.split(spade_X, y, groups=groups):
        cal_s = ProbabilityCalibrator("isotonic").fit(p_spade_raw[tr], y[tr])
        p_spade[te] = cal_s.transform(p_spade_raw[te])
        for k, (_, raw) in traditional.items():
            cal_t = ProbabilityCalibrator("isotonic").fit(raw[tr], y[tr])
            p_trad[k][te] = cal_t.transform(raw[te])
            X_tr, _ = LateFusion.design(cal_s.transform(p_spade_raw[tr]), cal_t.transform(raw[tr]))
            X_te, _ = LateFusion.design(p_spade[te], p_trad[k][te])
            f = LateFusion(non_negative_scores=True).fit(X_tr, y[tr], names)
            p_fusion[k][te] = f.predict_proba(X_te)
            coefs[k].append(f.result_.coef_)

    arms = {k: p_trad[k] for k in traditional}
    arms["SPADE content"] = p_spade
    for k, (short, _) in traditional.items():
        arms[f"avg({short},SPADE)"] = unweighted_average(p_spade, p_trad[k])
        arms[f"fusion({short}+SPADE)"] = p_fusion[k]
    p_pilfer = p_trad["PILFER (8/10)"]
    out = {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "arms": {k: evaluate_arm(y, p).as_dict() for k, p in arms.items()},
        "fusion_coef": dict(zip(names, np.mean(coefs["PILFER (8/10)"], axis=0).tolist())),
        "complementarity": complementarity_table(y, p_spade, p_pilfer),
        "delta_fusion_vs_pilfer": paired_bootstrap_ci(y, p_fusion["PILFER (8/10)"], p_pilfer, "pr_auc", seed=seed),
        "delta_fusion_vs_spade": paired_bootstrap_ci(y, p_fusion["PILFER (8/10)"], p_spade, "pr_auc", seed=seed),
        "fp_by_stratum": {},
    }
    if "Phishpedia" in traditional:
        p_pp = p_trad["Phishpedia"]
        out["phishpedia"] = {
            "fusion_coef": dict(zip(names, np.mean(coefs["Phishpedia"], axis=0).tolist())),
            "complementarity": complementarity_table(y, p_spade, p_pp),
            "delta_fusion_vs_phishpedia": paired_bootstrap_ci(y, p_fusion["Phishpedia"], p_pp, "pr_auc", seed=seed),
            "delta_fusion_vs_spade": paired_bootstrap_ci(y, p_fusion["Phishpedia"], p_spade, "pr_auc", seed=seed),
            "flagged_before_calibration": float(traditional["Phishpedia"][1].mean()),
        }
    # False-positive rate per ham stratum at threshold 0.5, plus recall on phishing.
    for src in ["easy_ham", "hard_ham", "phishing"]:
        m = (df["source"] == src).to_numpy()
        if m.sum() == 0:
            continue
        out["fp_by_stratum"][src] = {
            "n": int(m.sum()),
            **{k: float((p[m] >= 0.5).mean()) for k, p in arms.items()},
        }
    return out


def table_b() -> list[dict]:
    """How often PILFER's inputs exist at all, outside email."""
    rows = []
    for name in CORPORA:
        df = load_corpus(name)
        texts = df["text"].tolist()
        has_link = np.array([bool(extract_urls(t)) for t in texts])
        has_html = np.array([bool(_HTMLISH.search(t)) for t in texts])
        has_anchor = np.array([bool(re.search(r"<a\s+href", t, re.I)) for t in texts])
        rows.append({
            "corpus": name,
            "n": len(df),
            "has_link": float(has_link.mean()),
            "has_html": float(has_html.mean()),
            "has_anchor": float(has_anchor.mean()),
            "pilfer_defined": float((has_html & has_link).mean()),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--email-corpus", required=True)
    ap.add_argument("--email-preds", required=True)
    ap.add_argument("--phishpedia-brands", default=None, help="claimed brand per message (phishpedia_brands.py)")
    ap.add_argument("--phishpedia-kb", default=None, help="Phishpedia's brand -> domain list, as JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = load_email(Path(args.email_corpus), Path(args.email_preds),
                    Path(args.phishpedia_brands) if args.phishpedia_brands else None,
                    Path(args.phishpedia_kb) if args.phishpedia_kb else None)
    print(f"email corpus scored: n={len(df)} prevalence={df.y.mean():.3f}")
    print(f"  by source: {df.source.value_counts().to_dict()}")

    a = table_a(df, args.seed)
    line = "=" * 96
    print("\n" + line)
    print("TABLE A - PILFER'S HOME DOMAIN (Nazario phishing + SpamAssassin ham)")
    print(line)
    print(f"{'arm':<24s} {'PR-AUC':>8s} {'F1':>7s} {'Prec':>7s} {'Rec':>7s} {'R@1%FPR':>9s}")
    for k, m in a["arms"].items():
        print(f"{k:<24s} {m['pr_auc']:8.3f} {m['f1']:7.3f} {m['precision']:7.3f} "
              f"{m['recall']:7.3f} {m['recall_at_1pct_fpr']:9.3f}")

    print(f"\n  fusion - PILFER : {a['delta_fusion_vs_pilfer']['observed_diff']:+.3f} "
          f"[{a['delta_fusion_vs_pilfer']['ci_low']:+.3f},{a['delta_fusion_vs_pilfer']['ci_high']:+.3f}] "
          f"p={a['delta_fusion_vs_pilfer']['p_two_sided']:.3g}")
    print(f"  fusion - SPADE  : {a['delta_fusion_vs_spade']['observed_diff']:+.3f} "
          f"[{a['delta_fusion_vs_spade']['ci_low']:+.3f},{a['delta_fusion_vs_spade']['ci_high']:+.3f}] "
          f"p={a['delta_fusion_vs_spade']['p_two_sided']:.3g}")
    c = a["complementarity"]; n = a["n"]
    print(f"  complementarity : both={c['both_correct']/n:.1%} "
          f"SPADE-only={c['content_only_correct']/n:.1%} "
          f"PILFER-only={c['traditional_only_correct']/n:.1%} "
          f"neither={c['neither_correct']/n:.1%}")
    if "phishpedia" in a:
        pp = a["phishpedia"]
        for key, label in (("delta_fusion_vs_phishpedia", "fusion - Phishpedia"),
                           ("delta_fusion_vs_spade", "fusion - SPADE")):
            d = pp[key]
            print(f"  {label:<20s}: {d['observed_diff']:+.3f} [{d['ci_low']:+.3f},{d['ci_high']:+.3f}] "
                  f"p={d['p_two_sided']:.3g}   (Phishpedia fusion)")
        c = pp["complementarity"]
        print(f"  complementarity : both={c['both_correct']/n:.1%} "
              f"SPADE-only={c['content_only_correct']/n:.1%} "
              f"Phishpedia-only={c['traditional_only_correct']/n:.1%} "
              f"neither={c['neither_correct']/n:.1%}   (Phishpedia)")

    print("\n  flagged-scam rate by stratum (ham rows = false positives):")
    hdr = list(a["arms"].keys())
    print(f"    {'stratum':<12s} {'n':>5s}" + "".join(f"{h:>22s}" for h in hdr))
    for src, d in a["fp_by_stratum"].items():
        print(f"    {src:<12s} {d['n']:5d}" + "".join(f"{d[h]:>21.1%} " for h in hdr))

    b = table_b()
    print("\n" + line)
    print("TABLE B - OUTSIDE PILFER'S DOMAIN: ARE ITS INPUTS EVEN DEFINED?")
    print(line)
    print(f"{'corpus':<12s} {'n':>6s} {'has link':>10s} {'has HTML':>10s} "
          f"{'has <a href>':>13s} {'PILFER defined':>15s}")
    for r in b:
        print(f"{r['corpus']:<12s} {r['n']:6d} {r['has_link']:10.1%} {r['has_html']:10.1%} "
              f"{r['has_anchor']:13.1%} {r['pilfer_defined']:15.1%}")

    if args.out:
        Path(args.out).write_text(json.dumps({"table_a": a, "table_b": b}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
