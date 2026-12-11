"""Classification metrics and a paired bootstrap for F1 differences."""
import numpy as np


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn


def scores(y_true, y_pred):
    tp, fp, fn, tn = confusion(y_true, y_pred)
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _f1_rows(y, p):
    """F1 for each row of index-resampled label/prediction matrices."""
    tp = ((y == 1) & (p == 1)).sum(1)
    fp = ((y == 0) & (p == 1)).sum(1)
    fn = ((y == 1) & (p == 0)).sum(1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def paired_bootstrap_f1(y_true, pred_a, pred_b, n_boot=10000, seed=0):
    """F1(b) - F1(a) on the same messages, with a 95% percentile interval and two-sided p."""
    y = np.asarray(y_true, int)
    a, b = np.asarray(pred_a, int), np.asarray(pred_b, int)
    assert len(y) == len(a) == len(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = _f1_rows(y[idx], b[idx]) - _f1_rows(y[idx], a[idx])
    observed = scores(y, b)["f1"] - scores(y, a)["f1"]
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "diff": observed,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p": float(min(p, 1.0)),
        "n": int(len(y)),
    }
