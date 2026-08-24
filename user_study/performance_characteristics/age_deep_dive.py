from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

import config.viz_config as viz_config

# reportlab is imported lazily inside build_pdf so the statistical analyses in
# this module can run without the PDF report dependency installed.
from .analysis_review import (
    RESULTS_DIR, prepare, extract_demographics, subject_table, two_way_cluster_cov, py,
)
from .paper_reanalysis import four_cell_interaction, mean_ci


OUT = RESULTS_DIR / "user_study_reanalysis"
FIG = OUT / "figures"
TABLE = OUT / "tables"
PDF_OUT = OUT / "age_robustness_addendum.pdf"
COLORS = {"control": "#4C78A8", "plain": "#F58518", "pt": "#54A24B"}
LABELS = {"control": "Control", "plain": "Plain", "pt": "PT"}
GROUPS = ["control", "plain", "pt"]


def setup():
    for p in [OUT, FIG, TABLE, PDF_OUT.parent]:
        p.mkdir(parents=True, exist_ok=True)
    # Shared paper style; constrained_layout off because these figures place
    # their own axes with tight_layout()/subplots_adjust().
    viz_config.set_paper_style(constrained_layout=False)
    # Figure-specific deviations from the shared config.
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .7,
        "figure.dpi": 150, "savefig.dpi": 300,
    })


def savefig(fig, stem):
    png, pdf = FIG / f"{stem}.png", FIG / f"{stem}.pdf"
    viz_config.save_fig(png, fig=fig, dpi=300, facecolor="white")
    viz_config.save_fig(pdf, fig=fig, facecolor="white")
    plt.close(fig)
    return png, pdf


def rcs_raw(x, knots):
    """Restricted cubic spline basis with one linear and K-2 nonlinear terms."""
    x = np.asarray(x, float)
    knots = np.asarray(knots, float)
    scale = (knots[-1] - knots[0]) ** 2
    out = [(x - knots[0]) / (knots[-1] - knots[0])]
    last_gap = knots[-1] - knots[-2]
    for j in range(len(knots) - 2):
        d_j = np.maximum(x - knots[j], 0) ** 3
        d_penultimate = np.maximum(x - knots[-2], 0) ** 3
        d_last = np.maximum(x - knots[-1], 0) ** 3
        term = (
            d_j
            - d_penultimate * (knots[-1] - knots[j]) / last_gap
            + d_last * (knots[-2] - knots[j]) / last_gap
        ) / scale
        out.append(term)
    return np.column_stack(out)


def make_rcs_spec(age):
    knots = np.quantile(np.asarray(age, float), [.05, .35, .65, .95])
    raw = rcs_raw(age, knots)
    center = raw.mean(axis=0)
    scale = raw.std(axis=0, ddof=0)
    return {"knots": knots, "center": center, "scale": scale}


def rcs_transform(age, spec):
    return (rcs_raw(age, spec["knots"]) - spec["center"]) / spec["scale"]


def fit_logit(x, y, subject, message):
    beta = np.zeros(x.shape[1])
    for _ in range(300):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        step = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    cov = two_way_cluster_cov(x, y - mu, w, subject, message, True)
    return beta, cov


def full_spline_design(d, basis):
    post = d.post.astype(float).to_numpy()
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    columns = {
        "intercept": np.ones(len(d)), "post": post, "plain": plain, "pt": pt,
        "plain_post": plain * post, "pt_post": pt * post,
        "true_label": d.true_label.astype(float).to_numpy(),
    }
    for j in range(basis.shape[1]):
        b = basis[:, j]
        columns[f"age{j}"] = b
        columns[f"post_age{j}"] = post * b
        columns[f"plain_age{j}"] = plain * b
        columns[f"pt_age{j}"] = pt * b
        columns[f"plain_post_age{j}"] = plain * post * b
        columns[f"pt_post_age{j}"] = pt * post * b
    return np.column_stack(list(columns.values())), list(columns)


def full_spline_row(names, group, post, basis, true_label):
    plain, pt = float(group == "plain"), float(group == "pt")
    values = {
        "intercept": 1., "post": float(post), "plain": plain, "pt": pt,
        "plain_post": plain * post, "pt_post": pt * post,
        "true_label": float(true_label),
    }
    for j, b in enumerate(basis):
        values[f"age{j}"] = b
        values[f"post_age{j}"] = post * b
        values[f"plain_age{j}"] = plain * b
        values[f"pt_age{j}"] = pt * b
        values[f"plain_post_age{j}"] = plain * post * b
        values[f"pt_post_age{j}"] = pt * post * b
    return np.array([values[n] for n in names], float)


def marginal_did_spline(beta, cov, names, basis, group, reference):
    est = 0.; grad = np.zeros(len(beta))
    for label in [0, 1]:
        for g, post, sign in [(group, 1, 1), (group, 0, -1),
                              (reference, 1, -1), (reference, 0, 1)]:
            x = full_spline_row(names, g, post, basis, label)
            p = float(expit(x @ beta))
            est += .5 * sign * p
            grad += .5 * sign * p * (1 - p) * x
    se = math.sqrt(max(0., float(grad @ cov @ grad)))
    return est, se, est - 1.96 * se, est + 1.96 * se


def joint_wald(beta, cov, names, left_prefix, right_prefix=None):
    rows = []
    for j in range(3):
        c = np.zeros(len(names))
        c[names.index(f"{left_prefix}{j}")] = 1
        if right_prefix:
            c[names.index(f"{right_prefix}{j}")] = -1
        rows.append(c)
    c = np.vstack(rows)
    theta = c @ beta
    vc = c @ cov @ c.T
    stat = float(theta @ np.linalg.pinv(vc) @ theta)
    return {"chi2": stat, "df": 3, "p": float(stats.chi2.sf(stat, 3))}


def spline_change_model(trials, spec):
    basis = rcs_transform(trials.age.to_numpy(), spec)
    x, names = full_spline_design(trials, basis)
    beta, cov = fit_logit(x, trials.correct_calc.to_numpy(float),
                          trials.subject.to_numpy(), trials.message_id.to_numpy())
    tests = {
        "pt_vs_control": joint_wald(beta, cov, names, "pt_post_age"),
        "plain_vs_control": joint_wald(beta, cov, names, "plain_post_age"),
        "pt_vs_plain": joint_wald(beta, cov, names, "pt_post_age", "plain_post_age"),
    }
    grid = np.arange(20, 82, 1)
    grid_basis = rcs_transform(grid, spec)
    rows = []
    for age, b in zip(grid, grid_basis):
        for group, reference in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            est, se, lo, hi = marginal_did_spline(beta, cov, names, b, group, reference)
            rows.append({"age": age, "contrast": f"{LABELS[group]} - {LABELS[reference]}",
                         "estimate": est, "se": se, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows), tests


def adjusted_spline_design(d, basis):
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    base = d.baseline_c.astype(float).to_numpy()
    columns = {
        "intercept": np.ones(len(d)), "plain": plain, "pt": pt,
        "baseline": base, "plain_baseline": plain * base,
        "pt_baseline": pt * base, "true_label": d.true_label.astype(float).to_numpy(),
    }
    for j in range(basis.shape[1]):
        b = basis[:, j]
        columns[f"age{j}"] = b
        columns[f"plain_age{j}"] = plain * b
        columns[f"pt_age{j}"] = pt * b
    return np.column_stack(list(columns.values())), list(columns)


def adjusted_spline_row(names, group, basis, label, baseline_c=0.):
    plain, pt = float(group == "plain"), float(group == "pt")
    values = {
        "intercept": 1., "plain": plain, "pt": pt,
        "baseline": baseline_c, "plain_baseline": plain * baseline_c,
        "pt_baseline": pt * baseline_c, "true_label": float(label),
    }
    for j, b in enumerate(basis):
        values[f"age{j}"] = b
        values[f"plain_age{j}"] = plain * b
        values[f"pt_age{j}"] = pt * b
    return np.array([values[n] for n in names], float)


def adjusted_spline_model(trials, spec):
    d = trials[trials.post.eq(1)].copy()
    d["baseline_c"] = d.baseline_acc - trials.drop_duplicates("subject").baseline_acc.mean()
    basis = rcs_transform(d.age.to_numpy(), spec)
    x, names = adjusted_spline_design(d, basis)
    beta, cov = fit_logit(x, d.correct_calc.to_numpy(float),
                          d.subject.to_numpy(), d.message_id.to_numpy())
    tests = {
        "pt_vs_control": joint_wald(beta, cov, names, "pt_age"),
        "plain_vs_control": joint_wald(beta, cov, names, "plain_age"),
        "pt_vs_plain": joint_wald(beta, cov, names, "pt_age", "plain_age"),
    }
    rows = []
    grid = np.arange(20, 82, 1)
    for age, b in zip(grid, rcs_transform(grid, spec)):
        for group, reference in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            est = 0.; grad = np.zeros(len(beta))
            for label in [0, 1]:
                for g, sign in [(group, 1), (reference, -1)]:
                    xrow = adjusted_spline_row(names, g, b, label, 0.)
                    p = float(expit(xrow @ beta))
                    est += .5 * sign * p
                    grad += .5 * sign * p * (1 - p) * xrow
            se = math.sqrt(max(0., float(grad @ cov @ grad)))
            rows.append({"age": age, "contrast": f"{LABELS[group]} - {LABELS[reference]}",
                         "estimate": est, "se": se, "ci_low": est - 1.96 * se,
                         "ci_high": est + 1.96 * se})
    return pd.DataFrame(rows), tests


def threshold_adjusted_interaction(trials, cutoff):
    d = trials[trials.post.eq(1)].copy()
    d["old"] = d.age.ge(cutoff).astype(float)
    d["baseline_c"] = d.baseline_acc - trials.drop_duplicates("subject").baseline_acc.mean()
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    old = d.old.to_numpy(float)
    base = d.baseline_c.to_numpy(float)
    columns = {
        "intercept": np.ones(len(d)), "plain": plain, "pt": pt, "old": old,
        "plain_old": plain * old, "pt_old": pt * old,
        "baseline": base, "plain_baseline": plain * base,
        "pt_baseline": pt * base, "old_baseline": old * base,
        "true_label": d.true_label.astype(float).to_numpy(),
    }
    names = list(columns); x = np.column_stack(list(columns.values()))
    beta, cov = fit_logit(x, d.correct_calc.to_numpy(float), d.subject.to_numpy(), d.message_id.to_numpy())

    def row(group, old_value, label):
        pl, pp = float(group == "plain"), float(group == "pt")
        vals = {"intercept": 1., "plain": pl, "pt": pp, "old": old_value,
                "plain_old": pl * old_value, "pt_old": pp * old_value,
                "baseline": 0., "plain_baseline": 0., "pt_baseline": 0.,
                "old_baseline": 0., "true_label": label}
        return np.array([vals[n] for n in names], float)

    est = 0.; grad = np.zeros(len(beta))
    for label in [0, 1]:
        for group, old_value, sign in [
            ("pt", 1, 1), ("control", 1, -1),
            ("pt", 0, -1), ("control", 0, 1),
        ]:
            xr = row(group, old_value, label)
            p = float(expit(xr @ beta))
            est += .5 * sign * p
            grad += .5 * sign * p * (1 - p) * xr
    se = math.sqrt(max(0., float(grad @ cov @ grad)))
    return {"estimate": est, "se": se, "ci_low": est - 1.96 * se,
            "ci_high": est + 1.96 * se, "p": float(2 * stats.norm.sf(abs(est / se)))}


def threshold_curve(subj, trials):
    rows = []
    for cutoff in range(50, 63):
        subj["old_tmp"] = subj.age.ge(cutoff).astype(int)
        raw = four_cell_interaction(subj, "old_tmp", "pt", "control")
        adj = threshold_adjusted_interaction(trials, cutoff)
        rows.append({
            "cutoff": cutoff, "older_pt_n": int(((subj.group == "pt") & (subj.age >= cutoff)).sum()),
            "raw_estimate": raw["estimate"], "raw_ci_low": raw["ci_low"],
            "raw_ci_high": raw["ci_high"], "raw_p": raw["p"],
            "adjusted_estimate": adj["estimate"], "adjusted_ci_low": adj["ci_low"],
            "adjusted_ci_high": adj["ci_high"], "adjusted_p": adj["p"],
        })
    subj.drop(columns=["old_tmp"], inplace=True)
    return pd.DataFrame(rows)


def age_band_summary(subj):
    d = subj.copy()
    d["age_band"] = pd.cut(d.age, [18, 39, 59, 200], labels=["19-39", "40-59", "60+"])
    rows = []
    for (band, group), z in d.groupby(["age_band", "group"], observed=True):
        for metric in ["baseline_acc", "testing_acc", "gain"]:
            mean, lo, hi, n = mean_ci(z[metric])
            rows.append({"age_band": str(band), "group": group, "metric": metric,
                         "mean": mean, "ci_low": lo, "ci_high": hi, "n": n})
    return pd.DataFrame(rows)


def older_profile(subj):
    d = subj.copy(); d["old60"] = d.age.ge(60)
    rows = []
    for old in [False, True]:
        for g in GROUPS:
            z = d[(d.old60 == old) & d.group.eq(g)]
            rows.append({
                "age_group": "60+" if old else "<60", "group": g, "n": len(z),
                "baseline": z.baseline_acc.mean(), "post": z.testing_acc.mean(), "gain": z.gain.mean(),
                "baseline_7of8_or_better": z.baseline_acc.ge(.875).mean(),
                "baseline_8of8": z.baseline_acc.eq(1.).mean(),
            })
    return pd.DataFrame(rows)


def preference_by_age(raw, demos):
    rows = []
    for group, df in raw.items():
        z = df[(df.trial_index == 33) & df.response.map(lambda x: isinstance(x, dict))].drop_duplicates("subject")
        for _, r in z.iterrows():
            order = r.get("order"); chosen = r.response.get("preferred")
            if not isinstance(order, list):
                continue
            by_letter = {item["letter"]: item["version"] for item in order}
            preferred = {"control": "control", "v1": "pt", "v2": "plain"}.get(by_letter.get(chosen))
            rows.append({"subject": r.subject, "group": group, "preferred": preferred})
    d = pd.DataFrame(rows).merge(demos, on=["subject", "group"], how="left")
    d["age_group"] = np.where(d.age.ge(60), "60+", "<60")
    d["preferred_pt"] = d.preferred.eq("pt")
    tab = d.groupby("age_group").preferred_pt.agg(["sum", "count", "mean"]).reset_index()
    odds, p = stats.fisher_exact(pd.crosstab(d.age_group, d.preferred_pt).to_numpy())
    return tab, {"fisher_odds_ratio": float(odds), "p": float(p)}


def age_correlations(subj):
    rows = []
    for group in ["all"] + GROUPS:
        z = subj if group == "all" else subj[subj.group.eq(group)]
        for metric in ["baseline_acc", "testing_acc", "gain"]:
            r, p = stats.pearsonr(z.age, z[metric])
            rho, sp = stats.spearmanr(z.age, z[metric])
            rows.append({"group": group, "metric": metric, "pearson_r": r, "pearson_p": p,
                         "spearman_rho": rho, "spearman_p": sp})
    return pd.DataFrame(rows)


def participant_spline_permutation(subj, spec, adjusted=False, reps=10000, seed=20260813):
    """Randomization-aligned participant-level age-moderation test for PT vs Control."""
    d = subj[subj.group.isin(["control", "pt"])].copy().reset_index(drop=True)
    basis = rcs_transform(d.age.to_numpy(), spec)
    y = d.testing_acc.to_numpy(float) if adjusted else d.gain.to_numpy(float)
    group = d.group.eq("pt").astype(float).to_numpy()
    baseline = (d.baseline_acc - d.baseline_acc.mean()).to_numpy(float)

    def statistic(g):
        if adjusted:
            x0 = np.column_stack([np.ones(len(d)), g, basis, baseline, g * baseline])
        else:
            x0 = np.column_stack([np.ones(len(d)), g, basis])
        x1 = np.column_stack([x0, g[:, None] * basis])
        b0 = np.linalg.lstsq(x0, y, rcond=None)[0]
        b1 = np.linalg.lstsq(x1, y, rcond=None)[0]
        rss0 = float(np.sum((y - x0 @ b0) ** 2))
        rss1 = float(np.sum((y - x1 @ b1) ** 2))
        q = basis.shape[1]
        df = len(d) - x1.shape[1]
        f = ((rss0 - rss1) / q) / (rss1 / df)
        return float(f), float(stats.f.sf(f, q, df))

    observed, parametric_p = statistic(group)
    rng = np.random.default_rng(seed + int(adjusted))
    exceed = 0
    for _ in range(reps):
        permuted, _ = statistic(rng.permutation(group))
        exceed += permuted >= observed
    return {"f": observed, "df1": basis.shape[1],
            "df2": len(d) - (2 + 2 * basis.shape[1] + (2 if adjusted else 0)),
            "parametric_p": parametric_p,
            "permutation_p": (exceed + 1) / (reps + 1), "reps": reps}


def participant_knot_sensitivity(subj):
    d = subj[subj.group.isin(["control", "pt"])].copy().reset_index(drop=True)
    group = d.group.eq("pt").astype(float).to_numpy()
    y = d.gain.to_numpy(float)
    rows = []
    for label, quantiles in [
        ("3 knots", [.10, .50, .90]),
        ("4 knots", [.05, .35, .65, .95]),
        ("5 knots", [.05, .275, .50, .725, .95]),
    ]:
        knots = np.quantile(subj.age, quantiles)
        basis = rcs_raw(d.age, knots)
        basis = (basis - basis.mean(axis=0)) / basis.std(axis=0)
        x0 = np.column_stack([np.ones(len(d)), group, basis])
        x1 = np.column_stack([x0, group[:, None] * basis])
        b0 = np.linalg.lstsq(x0, y, rcond=None)[0]
        b1 = np.linalg.lstsq(x1, y, rcond=None)[0]
        rss0 = float(np.sum((y - x0 @ b0) ** 2))
        rss1 = float(np.sum((y - x1 @ b1) ** 2))
        q = basis.shape[1]; df2 = len(d) - x1.shape[1]
        f = ((rss0 - rss1) / q) / (rss1 / df2)
        rows.append({"specification": label, "basis_df": q, "f": f,
                     "df2": df2, "p": float(stats.f.sf(f, q, df2)),
                     "knots": ";".join(f"{k:g}" for k in knots)})
    return pd.DataFrame(rows)


def plot_spline(change_curve, change_tests, adjusted_curve, adjusted_tests,
                participant_change, participant_adjusted):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15))
    specs = [
        (axes[0], change_curve, "A. Pre-to-post change contrast", "Difference in improvement (pp)"),
        (axes[1], adjusted_curve, "B. Baseline-adjusted post-test contrast", "Difference in post-test accuracy (pp)"),
    ]
    for ax, data, title, ylabel in specs:
        for contrast, color in [("PT - Control", COLORS["pt"]), ("PT - Plain", "#7A5195")]:
            z = data[data.contrast.eq(contrast)]
            ax.plot(z.age, z.estimate * 100, color=color, lw=2, label=contrast)
            ax.fill_between(z.age, z.ci_low * 100, z.ci_high * 100, color=color, alpha=.14)
        ax.axhline(0, color="#777777", lw=1, ls="--")
        ax.axvline(60, color="#999999", lw=.9, ls=":")
        ax.set_xlim(19, 81); ax.set_xlabel("Age"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].text(.02, .98,
                 f"Trial-clustered p={change_tests['pt_vs_control']['p']:.3f}; participant permutation p={participant_change['permutation_p']:.3f}",
                 transform=axes[0].transAxes, va="top", fontsize=7)
    axes[1].text(.02, .98,
                 f"Trial-clustered p={adjusted_tests['pt_vs_control']['p']:.3f}; participant permutation p={participant_adjusted['permutation_p']:.3f}",
                 transform=axes[1].transAxes, va="top", fontsize=7)
    fig.tight_layout(w_pad=2.1)
    return savefig(fig, "fig7_age_continuous_spline")


def plot_threshold(threshold):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), sharey=True)
    for ax, prefix, title, color in [
        (axes[0], "raw", "A. Change-score interaction", "#4C78A8"),
        (axes[1], "adjusted", "B. Baseline-adjusted interaction", "#54A24B"),
    ]:
        x = threshold.cutoff.to_numpy(); est = threshold[f"{prefix}_estimate"].to_numpy() * 100
        lo = threshold[f"{prefix}_ci_low"].to_numpy() * 100
        hi = threshold[f"{prefix}_ci_high"].to_numpy() * 100
        ax.fill_between(x, lo, hi, color=color, alpha=.15)
        ax.plot(x, est, marker="o", ms=3.5, color=color, lw=1.7)
        ax.axhline(0, color="#777777", lw=1, ls="--")
        ax.axvline(60, color="#999999", lw=.9, ls=":")
        ax.set_xticks([50, 52, 54, 56, 58, 60, 62])
        ax.set_xlabel("Definition of older adult (age >= cutoff)")
        ax.set_title(title)
    axes[0].set_ylabel("Older-vs-younger PT-Control interaction (pp)")
    for _, r in threshold.iterrows():
        if r.cutoff in [50, 55, 60, 62]:
            axes[0].text(r.cutoff, r.raw_ci_low * 100 - .8, f"n={int(r.older_pt_n)}",
                         ha="center", va="top", fontsize=6.5, color="#555555")
    fig.tight_layout(w_pad=2)
    return savefig(fig, "fig8_age_threshold_robustness")


def plot_older_profile(profile):
    older = profile[profile.age_group.eq("60+")].set_index("group").loc[GROUPS]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    ax = axes[0]
    for i, g in enumerate(GROUPS):
        ax.plot([0, 1], [older.loc[g, "baseline"] * 100, older.loc[g, "post"] * 100],
                marker="o", color=COLORS[g], lw=2, label=f"{LABELS[g]} (n={int(older.loc[g, 'n'])})")
    ax.set_xticks([0, 1], ["Baseline", "Post-test"]); ax.set_xlim(-.1, 1.1); ax.set_ylim(70, 95)
    ax.set_ylabel("Accuracy among participants age 60+ (%)")
    ax.set_title("A. Older-adult performance")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(axis="x", visible=False)

    ax = axes[1]; x = np.arange(3); width = .34
    ax.bar(x - width/2, older.baseline_7of8_or_better * 100, width, color="#72B7B2", label="At least 7/8")
    ax.bar(x + width/2, older.baseline_8of8 * 100, width, color="#4C78A8", label="8/8")
    for i, g in enumerate(GROUPS):
        ax.text(i - width/2, older.loc[g, "baseline_7of8_or_better"] * 100 + 2,
                f"{older.loc[g, 'baseline_7of8_or_better']*100:.0f}%", ha="center", fontsize=7)
        ax.text(i + width/2, older.loc[g, "baseline_8of8"] * 100 + 2,
                f"{older.loc[g, 'baseline_8of8']*100:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(x, [LABELS[g] for g in GROUPS]); ax.set_ylim(0, 95)
    ax.set_ylabel("Older participants (%)"); ax.set_title("B. Baseline ceiling among age 60+")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    return savefig(fig, "fig9_older_adult_profile")


def fmt_p(p):
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0")


def build_pdf(results, figs):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.2,
                              leading=10.5, spaceAfter=5))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=9,
                              leading=12, backColor=colors.HexColor("#EEF5F2"),
                              borderColor=colors.HexColor("#54A24B"), borderWidth=.8,
                              borderPadding=8, spaceAfter=10))
    doc = SimpleDocTemplate(str(PDF_OUT), pagesize=letter, rightMargin=.58*inch,
                            leftMargin=.58*inch, topMargin=.55*inch, bottomMargin=.55*inch,
                            title="Age Robustness Addendum")
    story = [Paragraph("Age Robustness Addendum", styles["Title"]),
             Paragraph("Scam user study: continuous moderation, threshold sensitivity, and ceiling diagnostics", styles["Heading2"]),
             Spacer(1, 6),
             Paragraph("<b>Bottom line.</b> Flexible models suggest a non-monotonic age pattern: PT's relative benefit peaks around ages 45-55 and declines in the sparse older tail. The signal is model-sensitive. It is significant in the trial-level spline model, but only suggestive in participant-level randomization inference and after baseline adjustment.", styles["Callout"])]
    story.append(Paragraph("1. Continuous age analysis", styles["Heading1"]))
    story.append(Image(str(figs["spline"]), width=7.0*inch, height=3.0*inch))
    ct, at = results["change_spline_tests"], results["adjusted_spline_tests"]
    pc, pa = results["participant_change_test"], results["participant_adjusted_test"]
    story.append(Paragraph(
        f"Restricted cubic splines use four prespecified quantile knots and avoid imposing a hard age boundary. "
        f"The trial-level PT-Control interaction was significant for pre-to-post change (p={fmt_p(ct['pt_vs_control']['p'])}) and suggestive after baseline adjustment (p={fmt_p(at['pt_vs_control']['p'])}). "
        f"Participant-level randomization inference was weaker (p={fmt_p(pc['permutation_p'])} and p={fmt_p(pa['permutation_p'])}, respectively). "
        f"PT-Plain heterogeneity was not reliable after baseline adjustment (p={fmt_p(at['pt_vs_plain']['p'])}). Confidence intervals widen sharply at older ages because few participants occupy the tail.", styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("2. Threshold specification curve", styles["Heading1"]))
    story.append(Image(str(figs["threshold"]), width=7.0*inch, height=3.0*inch))
    story.append(Paragraph(
        "The apparent negative interaction grows only when the cutoff reaches the sparse upper tail. At age 60 the PT older subgroup contains 14 participants; at age 62 it contains 10. The raw change-score interaction crosses p=.05 at selected high cutoffs. After baseline adjustment it remains non-significant through age 61 and reaches only p=.050 at age 62. This is threshold-sensitive evidence, not a stable older-adult treatment effect.", styles["Small"]))
    story.append(Paragraph("3. Why the age-60 result appears", styles["Heading1"]))
    story.append(Image(str(figs["profile"]), width=6.9*inch, height=2.9*inch))
    story.append(Paragraph(
        "Older PT participants began at 87.5% accuracy. Eleven of 14 already answered at least seven of eight baseline trials correctly, and five answered all eight correctly. The corresponding at-least-seven-of-eight rates were 50% in Control and 59% in Plain. The resulting lack of headroom makes raw change scores especially vulnerable to ceiling and regression-to-the-mean effects.", styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("4. Paper-safe interpretation", styles["Heading1"]))
    data = [["Question", "Finding", "Defensible conclusion"],
            ["Are older users worse at baseline?", "Age-baseline r=.011, p=.882", "No age deficit in this sample"],
            ["Does PT work differently with age?", f"Trial spline p={fmt_p(ct['pt_vs_control']['p'])}; permutation p={fmt_p(pc['permutation_p'])}", "Possible non-monotonic moderation"],
            ["Why is the age-60 PT gain negative?", "High baseline; n=14", "Ceiling-affected subgroup imbalance"],
            ["Do older users reject PT?", "65% prefer PT vs 59% below 60; p=.508", "No evidence of lower acceptance"]]
    table = Table(data, colWidths=[1.65*inch, 2.0*inch, 2.85*inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E6EEF5")),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#B8C4CE")),
        ("VALIGN", (0,0), (-1,-1), "TOP"), ("FONTSIZE", (0,0), (-1,-1), 7.7),
        ("LEADING", (0,0), (-1,-1), 9.3), ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
    ]))
    story.append(table); story.append(Spacer(1, 12))
    story.append(Paragraph("Recommended text", styles["Heading2"]))
    story.append(Paragraph(
        "Exploratory analyses suggest a non-monotonic relationship between age and the effect of PT-based feedback. In flexible spline models, PT's relative benefit was largest around ages 45-55 and attenuated after approximately age 60. This interaction was significant in the trial-level model but weaker under participant-level randomization inference and baseline adjustment. The apparent negative gain among participants aged 60 or older should not be interpreted as harm because the PT subgroup was small and began with substantially higher accuracy, leaving limited room for improvement.", styles["BodyText"]))

    def footer(canvas, doc_obj):
        canvas.saveState(); canvas.setFont("Helvetica", 7); canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(.58*inch, .3*inch, "Age robustness addendum")
        canvas.drawRightString(7.92*inch, .3*inch, f"Page {doc_obj.page}"); canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    setup()
    raw, trials, _ = prepare()
    demos = extract_demographics(raw)
    subj = subject_table(trials).merge(demos, on=["subject", "group"], how="left")
    trials = trials.merge(demos, on=["subject", "group"], how="left")
    trials = trials.merge(subj[["subject", "group", "baseline_acc"]], on=["subject", "group"], how="left")
    spec = make_rcs_spec(subj.age)
    change_curve, change_tests = spline_change_model(trials, spec)
    adjusted_curve, adjusted_tests = adjusted_spline_model(trials, spec)
    threshold = threshold_curve(subj, trials)
    bands = age_band_summary(subj)
    profile = older_profile(subj)
    preference, preference_test = preference_by_age(raw, demos)
    correlations = age_correlations(subj)
    participant_change = participant_spline_permutation(subj, spec, adjusted=False)
    participant_adjusted = participant_spline_permutation(subj, spec, adjusted=True)
    knot_sensitivity = participant_knot_sensitivity(subj)

    change_curve.to_csv(TABLE / "age_spline_change_effects.csv", index=False)
    adjusted_curve.to_csv(TABLE / "age_spline_baseline_adjusted_effects.csv", index=False)
    threshold.to_csv(TABLE / "age_threshold_specification_curve.csv", index=False)
    bands.to_csv(TABLE / "age_three_band_descriptive.csv", index=False)
    profile.to_csv(TABLE / "older_adult_profile.csv", index=False)
    preference.to_csv(TABLE / "preference_by_age.csv", index=False)
    correlations.to_csv(TABLE / "age_outcome_correlations.csv", index=False)
    knot_sensitivity.to_csv(TABLE / "age_spline_knot_sensitivity.csv", index=False)

    fig_spline = plot_spline(change_curve, change_tests, adjusted_curve, adjusted_tests,
                             participant_change, participant_adjusted)[0]
    fig_threshold = plot_threshold(threshold)[0]
    fig_profile = plot_older_profile(profile)[0]

    results = {
        "rcs_knots": list(map(float, spec["knots"])),
        "change_spline_tests": change_tests,
        "adjusted_spline_tests": adjusted_tests,
        "participant_change_test": participant_change,
        "participant_adjusted_test": participant_adjusted,
        "participant_knot_sensitivity": knot_sensitivity.to_dict("records"),
        "preference_test": preference_test,
        "age_correlations": correlations.to_dict("records"),
        "age60_profile": profile[profile.age_group.eq("60+")].to_dict("records"),
    }
    (OUT / "age_robustness_results.json").write_text(json.dumps(py(results), indent=2))
    build_pdf(results, {"spline": fig_spline, "threshold": fig_threshold, "profile": fig_profile})
    print(json.dumps({"pdf": str(PDF_OUT), "results": py(results)}, indent=2))


if __name__ == "__main__":
    main()
