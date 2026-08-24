"""
Reporting metrics for the fusion experiment.

Threshold-free ranking quality (PR-AUC), operating-point quality at a
deployment-relevant false-positive budget, calibration, and paired significance
tests. The complementarity table is the one that actually answers the reviewer:
it shows how often each arm is right when the other is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y: np.ndarray, p: np.ndarray, max_fpr: float = 0.01) -> float:
    """Recall at the highest threshold whose FPR stays within budget.

    On an inbox-scale stream a detector is only usable at a low false-positive
    rate, so headline F1 at 0.5 overstates deployability. Returns 0.0 if no
    threshold meets the budget.
    """
    y = np.asarray(y, dtype=int)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= max_fpr
    return float(np.max(tpr[ok])) if ok.any() else 0.0


def expected_calibration_error(
    y: np.ndarray, p: np.ndarray, n_bins: int = 10
) -> float:
    """Equal-width binned |accuracy - confidence|, weighted by bin mass."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(ece)


@dataclass
class ArmMetrics:
    n: int
    prevalence: float
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    recall_at_1pct_fpr: float
    brier: float
    ece: float
    threshold: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_arm(
    y: np.ndarray, p: np.ndarray, threshold: float = 0.5
) -> ArmMetrics:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    return ArmMetrics(
        n=int(len(y)),
        prevalence=float(y.mean()),
        pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        f1=float(f1_score(y, yhat, zero_division=0)),
        precision=float(precision_score(y, yhat, zero_division=0)),
        recall=float(recall_score(y, yhat, zero_division=0)),
        recall_at_1pct_fpr=recall_at_fpr(y, p, 0.01),
        brier=float(brier_score_loss(y, p)),
        ece=expected_calibration_error(y, p),
        threshold=float(threshold),
    )


def complementarity_table(
    y: np.ndarray,
    p_content: np.ndarray,
    p_trad: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, int]:
    """Counts of which arm was correct. The core evidence for complementarity."""
    y = np.asarray(y, dtype=int)
    c = (np.asarray(p_content) >= threshold).astype(int) == y
    t = (np.asarray(p_trad) >= threshold).astype(int) == y
    return {
        "both_correct": int(np.sum(c & t)),
        "content_only_correct": int(np.sum(c & ~t)),
        "traditional_only_correct": int(np.sum(~c & t)),
        "neither_correct": int(np.sum(~c & ~t)),
    }


def mcnemar_test(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Exact McNemar on the discordant pairs of two classifiers' correctness."""
    y = np.asarray(y, dtype=int)
    a = (np.asarray(p_a) >= threshold).astype(int) == y
    b = (np.asarray(p_b) >= threshold).astype(int) == y
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(n10, n, 0.5).pvalue)
    return {"a_only_correct": n10, "b_only_correct": n01, "p_value": p}


def paired_bootstrap_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric: str = "pr_auc",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """CI on the paired difference metric(a) - metric(b), resampling messages."""
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)
    rng = np.random.default_rng(seed)

    def score(yy, pp) -> float:
        if yy.sum() == 0 or (1 - yy).sum() == 0:
            return float("nan")
        if metric == "pr_auc":
            return float(average_precision_score(yy, pp))
        if metric == "roc_auc":
            return float(roc_auc_score(yy, pp))
        if metric == "f1":
            return float(f1_score(yy, (pp >= 0.5).astype(int), zero_division=0))
        if metric == "recall_at_1pct_fpr":
            return recall_at_fpr(yy, pp, 0.01)
        raise ValueError(f"unknown metric {metric}")

    obs = score(y, p_a) - score(y, p_b)
    diffs = np.empty(n_boot, dtype=float)
    n = len(y)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = score(y[idx], p_a[idx]) - score(y[idx], p_b[idx])
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Ties count toward both tails, so 2*min(...) can exceed 1 when many
    # bootstrap differences are exactly zero (common when two arms agree on
    # nearly every message). Clamp to a valid probability.
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "observed_diff": float(obs),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": float(min(p, 1.0)),
    }


def stratified_report(
    y: np.ndarray,
    p: np.ndarray,
    strata: Mapping[str, np.ndarray],
    threshold: float = 0.5,
) -> dict[str, dict]:
    """Per-stratum metrics, e.g. {'has_url': mask, 'no_url': ~mask}.

    Required for any URL-confounded corpus: a single pooled number hides whether
    the traditional arm is doing provenance reasoning or just detecting that a
    URL exists.
    """
    out: dict[str, dict] = {}
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    for name, mask in strata.items():
        m = np.asarray(mask, dtype=bool)
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            out[name] = {"n": int(m.sum()), "note": "degenerate stratum"}
            continue
        out[name] = evaluate_arm(y[m], p[m], threshold).as_dict()
    return out


def confound_audit(y: np.ndarray, feature: np.ndarray, name: str) -> dict[str, float]:
    """How well does a single feature alone separate the classes?

    Run this on every candidate provenance feature before trusting a fusion
    result. A feature that alone reaches high F1 (URL presence on SmishX reaches
    0.92) is a corpus artifact, not a detection signal.
    """
    y = np.asarray(y, dtype=int)
    f = np.asarray(feature, dtype=float)
    yhat = (f > 0).astype(int)
    return {
        "feature": name,
        "alone_f1": float(f1_score(y, yhat, zero_division=0)),
        "alone_precision": float(precision_score(y, yhat, zero_division=0)),
        "alone_recall": float(recall_score(y, yhat, zero_division=0)),
        "rate_pos_class": float(f[y == 1].mean()) if (y == 1).any() else float("nan"),
        "rate_neg_class": float(f[y == 0].mean()) if (y == 0).any() else float("nan"),
    }
