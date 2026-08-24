"""
Calibrated decision-level late fusion for the fusion experiment.

    p_F = sigmoid( b0 + bC*logit(pC~) + bT*logit(pT~) + gamma'm + delta'h )

where pC is the SPADE content risk, pT the traditional provenance/context risk,
m the metadata-availability indicators, and h a small set of interpretable
cross-signal interactions.

Two choices matter for the reviewer response and are enforced here:

1. Late fusion, not prompt concatenation. Feeding metadata into SPADE's prompt
   would confound "PT content and provenance are complementary" with "a bigger
   prompt helps". Keeping the arms separate lets us report the complementarity
   table (which arm was right when) directly.

2. Missing metadata is encoded as p_T = 0.5 plus an explicit availability flag,
   never as benign. Encoding "no URL" as evidence of legitimacy is exactly the
   shortcut that makes URL-presence-confounded corpora look solvable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

_EPS = 1e-6


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


class TemperatureScaler:
    """Single-parameter calibration for the content model's log-odds.

    Temperature scaling is the right primitive for a neural/LM scorer: it fixes
    over/under-confidence without moving the decision ranking, so SPADE's
    reported F1 is unchanged while its probabilities become usable in fusion.
    """

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        z = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=float)

        def nll(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            p = expit(z / t)
            p = np.clip(p, _EPS, 1 - _EPS)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        res = minimize(nll, x0=np.array([0.0]), method="L-BFGS-B")
        self.temperature_ = float(np.exp(res.x[0]))
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return expit(np.asarray(scores, dtype=float) / self.temperature_)

    def fit_transform(self, scores: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(scores, y).transform(scores)


class ProbabilityCalibrator:
    """Platt (logistic) or isotonic calibration for the traditional model."""

    def __init__(self, method: str = "isotonic") -> None:
        if method not in {"isotonic", "platt"}:
            raise ValueError("method must be 'isotonic' or 'platt'")
        self.method = method
        self._model = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=int)
        if self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self._model.fit(p, y)
        else:
            self._model = LogisticRegression(C=1e6, solver="lbfgs")
            self._model.fit(_safe_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self._model is None:
            raise RuntimeError("calibrator not fitted")
        if self.method == "isotonic":
            return np.clip(self._model.predict(p), _EPS, 1 - _EPS)
        return self._model.predict_proba(_safe_logit(p).reshape(-1, 1))[:, 1]


# ---------------------------------------------------------------------------
# Out-of-fold scores
# ---------------------------------------------------------------------------


def out_of_fold_scores(
    estimator,
    X,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """OOF positive-class probabilities, so fusion never trains on in-fold fits.

    When `groups` is given, folds are group-disjoint: the same sender, registered
    domain or campaign cannot appear in both the fit and the held-out half.
    """
    y = np.asarray(y, dtype=int)
    oof = np.zeros(len(y), dtype=float)

    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(np.zeros(len(y)), y)
    else:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        folds = splitter.split(np.zeros(len(y)), y, groups=np.asarray(groups))

    for tr, te in folds:
        est = clone(estimator)
        X_tr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
        X_te = X.iloc[te] if hasattr(X, "iloc") else X[te]
        est.fit(X_tr, y[tr])
        oof[te] = est.predict_proba(X_te)[:, 1]
    return oof


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


@dataclass
class FusionResult:
    coef_: np.ndarray
    intercept_: float
    names_: list[str]

    def summary(self) -> str:
        lines = [f"{'intercept':<34s} {self.intercept_:+.4f}"]
        lines += [f"{n:<34s} {c:+.4f}" for n, c in zip(self.names_, self.coef_)]
        return "\n".join(lines)


class LateFusion:
    """Logistic fusion with optional non-negativity on the two score terms.

    Constraining bC, bT >= 0 encodes the domain fact that neither a higher
    content risk nor a higher provenance risk may *lower* the fused risk. Without
    it, a correlated-feature fit can flip a sign and produce a model that is
    accurate in-sample but indefensible to a reviewer.
    """

    def __init__(self, non_negative_scores: bool = True, l2: float = 1.0) -> None:
        self.non_negative_scores = non_negative_scores
        self.l2 = l2
        self.result_: FusionResult | None = None

    @staticmethod
    def design(
        p_content: np.ndarray,
        p_trad: np.ndarray,
        availability: np.ndarray | None = None,
        interactions: np.ndarray | None = None,
        availability_names: Sequence[str] = (),
        interaction_names: Sequence[str] = (),
    ) -> tuple[np.ndarray, list[str]]:
        cols = [_safe_logit(p_content), _safe_logit(p_trad)]
        names = ["logit_content", "logit_traditional"]
        if availability is not None:
            a = np.asarray(availability, dtype=float)
            a = a.reshape(len(a), -1)
            cols += [a[:, i] for i in range(a.shape[1])]
            names += list(availability_names) or [f"avail_{i}" for i in range(a.shape[1])]
        if interactions is not None:
            h = np.asarray(interactions, dtype=float)
            h = h.reshape(len(h), -1)
            cols += [h[:, i] for i in range(h.shape[1])]
            names += list(interaction_names) or [f"inter_{i}" for i in range(h.shape[1])]
        return np.column_stack(cols), names

    def fit(self, X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> "LateFusion":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_feat = X.shape[1]

        def obj(w: np.ndarray) -> float:
            b0, beta = w[0], w[1:]
            p = np.clip(expit(b0 + X @ beta), _EPS, 1 - _EPS)
            nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            return float(nll + self.l2 * np.sum(beta**2) / (2 * len(y)))

        bounds: list[tuple[float | None, float | None]] = [(None, None)]
        for i in range(n_feat):
            if self.non_negative_scores and i < 2:
                bounds.append((0.0, None))
            else:
                bounds.append((None, None))

        res = minimize(obj, x0=np.zeros(n_feat + 1), method="L-BFGS-B", bounds=bounds)
        self.result_ = FusionResult(
            coef_=res.x[1:], intercept_=float(res.x[0]), names_=list(names)
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("fusion not fitted")
        X = np.asarray(X, dtype=float)
        return expit(self.result_.intercept_ + X @ self.result_.coef_)


def unweighted_average(p_content: np.ndarray, p_trad: np.ndarray) -> np.ndarray:
    """Arm 4 of the fusion matrix: calibrated mean, no learned weights."""
    return (np.asarray(p_content, float) + np.asarray(p_trad, float)) / 2.0
