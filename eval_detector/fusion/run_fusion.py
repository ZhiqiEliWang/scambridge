"""
Fusion runner: traditional provenance/entity layer vs SPADE content layer vs
calibrated late fusion, across every corpus we have SPADE predictions for.

Usage
-----
    python -m eval_detector.fusion.run_fusion --corpus all
    python -m eval_detector.fusion.run_fusion --corpus smishx

Each corpus is built directly from its SPADE prediction file, which carries the
message, the ground-truth label, the predicted label and the PT indicator
vector. Building from one file avoids id-alignment bugs between corpus and
predictions.

Two standing caveats, reported in the output rather than hidden:

1. The "traditional" arm is NOT PILFER. Of PILFER's ten features only four
   survive on messages without HTML bodies (IP-based URLs, link count, domain
   count, dots-in-links). Domain age is time-variant and excluded by the decay
   constraint; href mismatch, "here"-links, HTML-ness and JavaScript need an
   HTML email body; the SpamAssassin arm is not wired up. No corpus available
   to us supports a faithful PILFER replication.

2. The content arm is a head over SPADE's PT indicator vector plus its hard
   label, because the stored inference outputs contain no token logprobs. A
   final table should use true scam=1 vs scam=0 log-odds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eval_detector.fusion.features import (
    _NUMERIC_FEATURES,
    build_feature_frame,
    extract_urls,
)
from eval_detector.fusion.late_fusion import (
    LateFusion,
    ProbabilityCalibrator,
    out_of_fold_scores,
    unweighted_average,
)
from eval_detector.fusion.metrics import (
    complementarity_table,
    confound_audit,
    evaluate_arm,
    paired_bootstrap_ci,
    stratified_report,
)

REPO = Path(__file__).resolve().parents[2]

# corpus -> SPADE prediction file. LOO corpora use the OOD student, matching the
# leave-one-out setting reported in the paper's generalization table.
CORPORA: dict[str, Path] = {
    "psyscam": REPO / "results/evals/loo/performance_psyscam_1458/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl",
    "ephishllm": REPO / "results/evals/loo/performance_ephishllm_1000/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl",
    "romance": REPO / "results/evals/loo/performance_romance_scams_1000/student-after-fine-tuning-OOD_qwen3_1.7b.jsonl",
    "smishx": REPO / "results/evals/ood/performance_smish_x/student-after-fine-tuning_qwen3_1.7b.jsonl",
}

PT_KEYS = [
    "Authority_and_Impersonation",
    "Urgency_and_Scarcity",
    "Pretext_and_Trust",
    "Fear_and_Intimidation",
    "Reciprocity",
    "Social_Proof",
    "Liking_and_Similarity",
    "Commitment_and_Consistency",
    "Phantom_Riches",
]

RULE_FEATURES = [
    "brand_domain_mismatch",
    "host_is_ip",
    "has_shortener",
    "risky_tld",
    "url_has_userinfo",
    "has_punycode",
]


def load_corpus(name: str) -> pd.DataFrame:
    path = CORPORA[name]
    if not path.exists():
        raise FileNotFoundError(f"missing predictions for {name}: {path}")
    recs = []
    for line in path.open():
        r = json.loads(line)
        if r.get("error"):
            continue
        try:
            feats = (json.loads(r.get("raw_output") or "{}") or {}).get("features", {}) or {}
        except (json.JSONDecodeError, TypeError):
            feats = {}
        rec = {
            "text": str(r.get("message") or ""),
            "y": int(r["ground_truth"]),
            "spade_label": int(r.get("prediction", 0)),
        }
        for k in PT_KEYS:
            rec[f"pt_{k}"] = int(bool(str(feats.get(k, "")).strip()))
        recs.append(rec)
    df = pd.DataFrame(recs)
    return df[df["text"].str.len() > 0].reset_index(drop=True)


def registered_domain_group(text: str, fallback: int) -> str:
    doms = sorted({u.registered_domain for u in extract_urls(text) if u.registered_domain})
    return doms[0] if doms else f"__nourl_{fallback}"


def build_traditional_model(numeric: list[str], categorical: list[str], kind: str):
    steps = [("num", StandardScaler(), numeric)]
    if categorical:
        steps.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), categorical)
        )
    pre = ColumnTransformer(steps)
    clf = (
        RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        if kind == "url_structural"
        else LogisticRegression(max_iter=2000, C=1.0)
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def run_corpus(name: str, folds: int, seed: int) -> dict:
    df = load_corpus(name)
    y = df["y"].to_numpy()
    feats = build_feature_frame(df["text"].tolist())
    numeric = [c for c in _NUMERIC_FEATURES if c in feats.columns]
    categorical = ["tld"] if feats["tld"].nunique() > 1 else []
    groups = np.array([registered_domain_group(t, i) for i, t in enumerate(df["text"])])

    has_url = feats["has_url"].to_numpy(bool)
    cov = {
        "url_rate_scam": float(has_url[y == 1].mean()) if (y == 1).any() else float("nan"),
        "url_rate_benign": float(has_url[y == 0].mean()) if (y == 0).any() else float("nan"),
    }
    audit = confound_audit(y, feats["has_url"].to_numpy(), "has_url")

    n_splits = min(folds, int(min((y == 1).sum(), (y == 0).sum())))
    if n_splits < 2:
        raise ValueError(f"{name}: not enough samples per class for CV")

    pt_cols = [f"pt_{k}" for k in PT_KEYS]
    content_X = df[pt_cols + ["spade_label"]].astype(float)
    content_model = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    p_content_raw = out_of_fold_scores(content_model, content_X, y, groups, n_splits, seed)

    p_rule_raw = out_of_fold_scores(
        build_traditional_model(RULE_FEATURES, [], "logit"),
        feats[RULE_FEATURES], y, groups, n_splits, seed,
    )
    p_trad_raw = out_of_fold_scores(
        build_traditional_model(numeric, categorical, "url_structural"),
        feats[numeric + categorical], y, groups, n_splits, seed,
    )

    avail = feats[["has_url"]].to_numpy(float)
    inter = np.column_stack([
        df["pt_Authority_and_Impersonation"].to_numpy(float) * feats["brand_domain_mismatch"].to_numpy(float),
        df["pt_Urgency_and_Scarcity"].to_numpy(float) * feats["has_url"].to_numpy(float),
    ])
    names = ["logit_content", "logit_traditional", "avail_has_url",
             "authority_x_brand_mismatch", "urgency_x_has_url"]
    design_kw = dict(
        availability_names=["avail_has_url"],
        interaction_names=["authority_x_brand_mismatch", "urgency_x_has_url"],
    )

    # Calibration and the fusion fit are nested in a second group-aware K-fold.
    # Fitting either on the full OOF vector and scoring the same rows is
    # in-sample and inflates the fusion gain.
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_content = np.zeros(len(y)); p_rule = np.zeros(len(y))
    p_trad = np.zeros(len(y)); p_fusion = np.zeros(len(y))
    coefs = []
    for tr, te in outer.split(np.zeros(len(y)), y, groups=groups):
        cal_c = ProbabilityCalibrator("isotonic").fit(p_content_raw[tr], y[tr])
        cal_r = ProbabilityCalibrator("isotonic").fit(p_rule_raw[tr], y[tr])
        cal_t = ProbabilityCalibrator("isotonic").fit(p_trad_raw[tr], y[tr])
        p_content[te] = cal_c.transform(p_content_raw[te])
        p_rule[te] = cal_r.transform(p_rule_raw[te])
        p_trad[te] = cal_t.transform(p_trad_raw[te])
        X_tr, _ = LateFusion.design(
            cal_c.transform(p_content_raw[tr]), cal_t.transform(p_trad_raw[tr]),
            availability=avail[tr], interactions=inter[tr], **design_kw)
        X_te, _ = LateFusion.design(
            p_content[te], p_trad[te],
            availability=avail[te], interactions=inter[te], **design_kw)
        f = LateFusion(non_negative_scores=True).fit(X_tr, y[tr], names)
        p_fusion[te] = f.predict_proba(X_te)
        coefs.append(f.result_.coef_)

    arms = {
        "reputation_rules": p_rule,
        "url_structural": p_trad,
        "spade_content": p_content,
        "unweighted_avg": unweighted_average(p_content, p_trad),
        "learned_fusion": p_fusion,
    }
    return {
        "corpus": name,
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "coverage": cov,
        "has_url_alone": audit,
        "arms": {k: evaluate_arm(y, p).as_dict() for k, p in arms.items()},
        "fusion_coef_mean": dict(zip(names, np.mean(coefs, axis=0).tolist())),
        "fusion_coef_sd": dict(zip(names, np.std(coefs, axis=0).tolist())),
        "complementarity": complementarity_table(y, p_content, p_trad),
        "delta_fusion_vs_trad": paired_bootstrap_ci(y, p_fusion, p_trad, "pr_auc", seed=seed),
        "delta_fusion_vs_content": paired_bootstrap_ci(y, p_fusion, p_content, "pr_auc", seed=seed),
        "stratified_fusion": stratified_report(y, p_fusion, {"has_url": has_url, "no_url": ~has_url}),
    }


def print_big_table(results: list[dict]) -> None:
    line = "=" * 104
    print("\n" + line)
    print("PROVENANCE COVERAGE AND CONFOUND SEVERITY")
    print(line)
    print(f"{'corpus':<12s} {'n':>5s} {'prev':>6s} {'URL|scam':>9s} {'URL|benign':>11s} "
          f"{'has_url alone F1':>17s}  verdict")
    for r in results:
        c, a = r["coverage"], r["has_url_alone"]
        top = max(c["url_rate_scam"], c["url_rate_benign"])
        sev = ("CONFOUNDED" if a["alone_f1"] >= 0.70
               else "no coverage" if top < 0.10 else "usable")
        print(f"{r['corpus']:<12s} {r['n']:5d} {r['prevalence']:6.3f} "
              f"{c['url_rate_scam']:9.1%} {c['url_rate_benign']:11.1%} "
              f"{a['alone_f1']:17.3f}  {sev}")

    print("\n" + line)
    print("ARM COMPARISON  (PR-AUC / F1)")
    print(line)
    arm_names = ["reputation_rules", "url_structural", "spade_content",
                 "unweighted_avg", "learned_fusion"]
    print(f"{'corpus':<12s}" + "".join(f"{a:>18s}" for a in arm_names))
    for r in results:
        row = f"{r['corpus']:<12s}"
        for a in arm_names:
            m = r["arms"][a]
            row += f"{m['pr_auc']:>11.3f}/{m['f1']:.2f}"
        print(row)

    print("\n" + line)
    print("FUSION vs EACH ARM ALONE  (PR-AUC difference, paired bootstrap 95% CI)")
    print(line)
    print(f"{'corpus':<12s} {'fus-trad':>9s} {'95% CI':>18s} {'p':>7s}    "
          f"{'fus-content':>11s} {'95% CI':>18s} {'p':>7s}")
    for r in results:
        d1, d2 = r["delta_fusion_vs_trad"], r["delta_fusion_vs_content"]
        ci1 = f"[{d1['ci_low']:+.3f},{d1['ci_high']:+.3f}]"
        ci2 = f"[{d2['ci_low']:+.3f},{d2['ci_high']:+.3f}]"
        print(f"{r['corpus']:<12s} {d1['observed_diff']:+9.3f} {ci1:>18s} "
              f"{d1['p_two_sided']:7.3g}    {d2['observed_diff']:+11.3f} {ci2:>18s} "
              f"{d2['p_two_sided']:7.3g}")

    print("\n" + line)
    print("COMPLEMENTARITY  (share of messages each arm got right, threshold 0.5)")
    print(line)
    print(f"{'corpus':<12s} {'both':>8s} {'content only':>14s} {'trad only':>11s} {'neither':>9s}")
    for r in results:
        c, n = r["complementarity"], r["n"]
        print(f"{r['corpus']:<12s} {c['both_correct']/n:8.1%} "
              f"{c['content_only_correct']/n:14.1%} "
              f"{c['traditional_only_correct']/n:11.1%} {c['neither_correct']/n:9.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="all", choices=["all", *CORPORA])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    targets = list(CORPORA) if args.corpus == "all" else [args.corpus]
    results = []
    for name in targets:
        print(f"\n>>> {name}")
        try:
            r = run_corpus(name, args.folds, args.seed)
            results.append(r)
            print(f"    n={r['n']} prevalence={r['prevalence']:.3f} "
                  f"url|scam={r['coverage']['url_rate_scam']:.1%} "
                  f"url|benign={r['coverage']['url_rate_benign']:.1%}")
        except Exception as e:  # keep the sweep going; report what failed
            print(f"    FAILED: {type(e).__name__}: {e}")

    if results:
        print_big_table(results)

    if args.out:
        Path(args.out).write_text(
            json.dumps({"config": vars(args), "results": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
