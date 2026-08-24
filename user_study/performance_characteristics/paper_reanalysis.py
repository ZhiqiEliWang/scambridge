from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

import config.viz_config as viz_config

# reportlab is imported lazily inside build_pdf so the statistical analyses in
# this module can run without the PDF report dependency installed.
from .analysis_review import (
    RESULTS_DIR,
    prepare,
    extract_demographics,
    subject_table,
    welch_contrast,
    holm,
    logistic_two_way,
    contrasts,
    two_way_cluster_cov,
    py,
)


OUT = RESULTS_DIR / "user_study_reanalysis"
FIG = OUT / "figures"
TABLE = OUT / "tables"
PDF_OUT = OUT / "user_study_reanalysis_report.pdf"
COLORS = {"control": "#4C78A8", "plain": "#F58518", "pt": "#54A24B"}
LABELS = {"control": "Control", "plain": "Plain", "pt": "PT"}
GROUPS = ["control", "plain", "pt"]


def setup_dirs():
    for p in [OUT, FIG, TABLE, PDF_OUT.parent]:
        p.mkdir(parents=True, exist_ok=True)


def paper_style():
    # Shared paper style; constrained_layout off because these figures place
    # their own axes with tight_layout()/subplots_adjust().
    viz_config.set_paper_style(constrained_layout=False)
    # Figure-specific deviations from the shared config.
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.7,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def savefig(fig, stem):
    png = FIG / f"{stem}.png"
    pdf = FIG / f"{stem}.pdf"
    viz_config.save_fig(png, fig=fig, dpi=300, facecolor="white")
    viz_config.save_fig(pdf, fig=fig, facecolor="white")
    plt.close(fig)
    return png, pdf


def mean_ci(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    crit = float(stats.t.ppf(.975, len(x) - 1))
    return mean, mean - crit * se, mean + crit * se, len(x)


def phase_summary(subj):
    rows = []
    for g in GROUPS:
        z = subj[subj.group.eq(g)]
        for phase, col in [("Baseline", "baseline_acc"), ("Post-test", "testing_acc")]:
            mean, lo, hi, n = mean_ci(z[col])
            rows.append({"group": g, "phase": phase, "mean": mean, "ci_low": lo, "ci_high": hi, "n": n})
    return pd.DataFrame(rows)


def main_gain_contrasts(subj):
    pairs = [("pt", "control"), ("plain", "control"), ("pt", "plain")]
    rows = []
    for a, b in pairs:
        r = welch_contrast(subj[subj.group.eq(a)].gain, subj[subj.group.eq(b)].gain)
        rows.append({"contrast": f"{LABELS[a]} - {LABELS[b]}", "left": a, "right": b,
                     "estimate": r["diff"], "ci_low": r["ci95"][0], "ci_high": r["ci95"][1],
                     "p": r["p"], "hedges_g": r["hedges_g"]})
    pads = holm([r["p"] for r in rows])
    for row, padj in zip(rows, pads):
        row["holm_p"] = padj
    return pd.DataFrame(rows)


def modifier_design(df, modifier):
    d = df.copy()
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    post = d.post.astype(float).to_numpy()
    mod = d[modifier].astype(float).to_numpy()
    columns = {
        "intercept": np.ones(len(d)),
        "post": post,
        "plain": plain,
        "pt": pt,
        "plain_post": plain * post,
        "pt_post": pt * post,
        "modifier": mod,
        "post_modifier": post * mod,
        "plain_modifier": plain * mod,
        "pt_modifier": pt * mod,
        "plain_post_modifier": plain * post * mod,
        "pt_post_modifier": pt * post * mod,
        "true_label": d.true_label.astype(float).to_numpy(),
    }
    xdf = pd.DataFrame(columns, index=d.index)
    return xdf.to_numpy(float), list(xdf.columns)


def fit_modifier_logit(df, modifier):
    x, names = modifier_design(df, modifier)
    y = df.correct_calc.to_numpy(float)
    beta = np.zeros(x.shape[1])
    for _ in range(200):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        h = x.T @ (w[:, None] * x)
        step = np.linalg.pinv(h) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    cov = two_way_cluster_cov(
        x, y - mu, w, df.subject.to_numpy(), df.message_id.to_numpy(), True
    )
    return beta, cov, names


def coef_contrast(beta, cov, names, weights):
    c = np.zeros(len(names))
    for name, value in weights.items():
        c[names.index(name)] = value
    est = float(c @ beta)
    se = float(math.sqrt(max(0, c @ cov @ c)))
    z = est / se if se else np.nan
    return {"estimate": est, "se": se, "z": z, "p": float(2 * stats.norm.sf(abs(z))),
            "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
            "odds_ratio": float(math.exp(est)),
            "or_ci_low": float(math.exp(est - 1.96 * se)),
            "or_ci_high": float(math.exp(est + 1.96 * se))}


def design_row(names, group, post, mod, true_label):
    plain = float(group == "plain")
    pt = float(group == "pt")
    values = {
        "intercept": 1., "post": float(post), "plain": plain, "pt": pt,
        "plain_post": plain * post, "pt_post": pt * post,
        "modifier": mod, "post_modifier": post * mod,
        "plain_modifier": plain * mod, "pt_modifier": pt * mod,
        "plain_post_modifier": plain * post * mod,
        "pt_post_modifier": pt * post * mod,
        "true_label": float(true_label),
    }
    return np.array([values[n] for n in names], float)


def marginal_did(beta, cov, names, group, reference, mod):
    estimate = 0.0
    grad = np.zeros(len(beta))
    for label in [0, 1]:
        for g, post, sign in [
            (group, 1, 1), (group, 0, -1), (reference, 1, -1), (reference, 0, 1)
        ]:
            x = design_row(names, g, post, mod, label)
            p = float(expit(x @ beta))
            estimate += .5 * sign * p
            grad += .5 * sign * p * (1 - p) * x
    se = float(math.sqrt(max(0, grad @ cov @ grad)))
    z = estimate / se if se else np.nan
    return {"estimate": estimate, "se": se, "ci_low": estimate - 1.96 * se,
            "ci_high": estimate + 1.96 * se, "p": float(2 * stats.norm.sf(abs(z)))}


def modifier_model_results(trials, modifier, modifier_label, values):
    beta, cov, names = fit_modifier_logit(trials, modifier)
    rows = []
    for value_label, value in values:
        for group, reference in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            r = marginal_did(beta, cov, names, group, reference, value)
            rows.append({"modifier": modifier_label, "level": value_label, "value": value,
                         "contrast": f"{LABELS[group]} - {LABELS[reference]}", **r})
    interactions = {
        "pt_vs_control": coef_contrast(beta, cov, names, {"pt_post_modifier": 1}),
        "plain_vs_control": coef_contrast(beta, cov, names, {"plain_post_modifier": 1}),
        "pt_vs_plain": coef_contrast(beta, cov, names,
                                      {"pt_post_modifier": 1, "plain_post_modifier": -1}),
    }
    return pd.DataFrame(rows), interactions, (beta, cov, names)


def subgroup_summary(subj, modifier, modifier_label, level_labels):
    rows = []
    for level in [0, 1]:
        for g in GROUPS:
            z = subj[(subj[modifier].astype(int) == level) & subj.group.eq(g)]
            b, blo, bhi, n = mean_ci(z.baseline_acc)
            t, tlo, thi, _ = mean_ci(z.testing_acc)
            gain, glo, ghi, _ = mean_ci(z.gain)
            rows.append({"modifier": modifier_label, "level": level_labels[level], "group": g,
                         "n": n, "baseline": b, "baseline_ci_low": blo, "baseline_ci_high": bhi,
                         "testing": t, "testing_ci_low": tlo, "testing_ci_high": thi,
                         "gain": gain, "gain_ci_low": glo, "gain_ci_high": ghi})
    return pd.DataFrame(rows)


def subgroup_gain_contrasts(subj, modifier, modifier_label, level_labels):
    rows = []
    for level in [0, 1]:
        z = subj[subj[modifier].astype(int).eq(level)]
        for a, b in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            r = welch_contrast(z[z.group.eq(a)].gain, z[z.group.eq(b)].gain)
            rows.append({"modifier": modifier_label, "level": level_labels[level],
                         "contrast": f"{LABELS[a]} - {LABELS[b]}", "estimate": r["diff"],
                         "ci_low": r["ci95"][0], "ci_high": r["ci95"][1], "p": r["p"]})
    return pd.DataFrame(rows)


def four_cell_interaction(subj, modifier, a, b):
    means, terms = {}, []
    for level in [0, 1]:
        for group in [a, b]:
            x = subj[(subj[modifier].astype(int) == level) & subj.group.eq(group)].gain.to_numpy(float)
            means[(level, group)] = x.mean()
            terms.append((x.var(ddof=1) / len(x), len(x)))
    est = (means[(1, a)] - means[(1, b)]) - (means[(0, a)] - means[(0, b)])
    variance = sum(v for v, _ in terms)
    se = math.sqrt(variance)
    df = variance ** 2 / sum(v ** 2 / (n - 1) for v, n in terms)
    crit = stats.t.ppf(.975, df)
    p = 2 * stats.t.sf(abs(est / se), df)
    return {"estimate": est, "se": se, "df": df, "ci_low": est - crit * se,
            "ci_high": est + crit * se, "p": p}


def secondary_metrics(trials):
    d = trials.copy()
    d["fp"] = ((d.true_label == 0) & (d.predicted == 1)).astype(int)
    d["fn"] = ((d.true_label == 1) & (d.predicted == 0)).astype(int)
    d["brier"] = (d.confidence / 100 - d.correct_calc) ** 2
    rows = []
    for (subject, group, phase), z in d.groupby(["subject", "group", "phase"]):
        ham = z[z.true_label.eq(0)]
        scam = z[z.true_label.eq(1)]
        rows.append({"subject": subject, "group": group, "phase": phase,
                     "accuracy": z.correct_calc.mean(), "fpr": ham.fp.mean(), "fnr": scam.fn.mean(),
                     "confidence": z.confidence.mean() / 100, "brier": z.brier.mean(),
                     "median_rt_s": z.rt.median() / 1000})
    s = pd.DataFrame(rows).pivot(index=["subject", "group"], columns="phase").reset_index()
    effects = []
    for metric in ["accuracy", "fpr", "fnr", "confidence", "brier", "median_rt_s"]:
        s[(metric, "change")] = s[(metric, "testing")] - s[(metric, "baseline")]
        for a, b in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            r = welch_contrast(s.loc[s[("group", "")].eq(a), (metric, "change")],
                               s.loc[s[("group", "")].eq(b), (metric, "change")])
            effects.append({"metric": metric, "contrast": f"{LABELS[a]} - {LABELS[b]}",
                            "estimate": r["diff"], "ci_low": r["ci95"][0],
                            "ci_high": r["ci95"][1], "p": r["p"]})
    return pd.DataFrame(effects)


def preference_table(raw):
    rows = []
    for group, df in raw.items():
        z = df[(df.trial_index == 33) & df.response.map(lambda x: isinstance(x, dict))].drop_duplicates("subject")
        for _, r in z.iterrows():
            order = r.get("order")
            if not isinstance(order, list):
                continue
            chosen = r.response.get("preferred")
            by_letter = {d["letter"]: d["version"] for d in order}
            version = {"control": "control", "v1": "pt", "v2": "plain"}.get(by_letter.get(chosen))
            rows.append({"assigned_group": group, "preferred": version})
    d = pd.DataFrame(rows)
    out = pd.crosstab(d.assigned_group, d.preferred).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    return out


def baseline_adjusted_post_model(trials, modifier):
    """Post-test logistic model with flexible group-specific baseline slopes.

    This is a diagnostic for demographic subgroup imbalance.  Standard errors
    are clustered by both participant and message, as in the primary model.
    """
    d = trials[trials.post.eq(1)].copy()
    d["baseline_c"] = d.baseline_acc - d.baseline_acc.mean()
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    mod = d[modifier].astype(float).to_numpy()
    base = d.baseline_c.astype(float).to_numpy()
    columns = {
        "intercept": np.ones(len(d)),
        "plain": plain,
        "pt": pt,
        "modifier": mod,
        "plain_modifier": plain * mod,
        "pt_modifier": pt * mod,
        "baseline": base,
        "plain_baseline": plain * base,
        "pt_baseline": pt * base,
        "modifier_baseline": mod * base,
        "true_label": d.true_label.astype(float).to_numpy(),
    }
    names = list(columns)
    x = np.column_stack(list(columns.values()))
    y = d.correct_calc.to_numpy(float)
    beta = np.zeros(x.shape[1])
    for _ in range(200):
        mu = expit(x @ beta)
        w = np.clip(mu * (1 - mu), 1e-8, None)
        step = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = expit(x @ beta)
    w = np.clip(mu * (1 - mu), 1e-8, None)
    cov = two_way_cluster_cov(
        x, y - mu, w, d.subject.to_numpy(), d.message_id.to_numpy(), True
    )
    effects = {
        "pt_vs_control": coef_contrast(beta, cov, names, {"pt_modifier": 1}),
        "plain_vs_control": coef_contrast(beta, cov, names, {"plain_modifier": 1}),
        "pt_vs_plain": coef_contrast(
            beta, cov, names, {"pt_modifier": 1, "plain_modifier": -1}
        ),
    }
    rows = []
    for key, label in [
        ("pt_vs_control", "PT - Control"),
        ("pt_vs_plain", "PT - Plain"),
        ("plain_vs_control", "Plain - Control"),
    ]:
        rows.append({"contrast": label, **effects[key]})
    return pd.DataFrame(rows), effects


def plot_main_accuracy(phase_df):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    xs = {"Baseline": 0, "Post-test": 1}
    for g in GROUPS:
        z = phase_df[phase_df.group.eq(g)].copy()
        x = np.array([xs[p] for p in z.phase])
        y = z["mean"].to_numpy() * 100
        lo = z.ci_low.to_numpy() * 100
        hi = z.ci_high.to_numpy() * 100
        ax.plot(x, y, marker="o", linewidth=2, color=COLORS[g], label=LABELS[g])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", color=COLORS[g], capsize=3)
        for xx, yy, n, phase in zip(x, y, z.n, z.phase):
            dx = {"control": -.055, "plain": 0, "pt": .055}[g]
            if (phase, g) == ("Baseline", "pt"):
                dy, va = -1.15, "top"
            elif (phase, g) == ("Baseline", "control"):
                dy, va = 1.45, "bottom"
            elif (phase, g) == ("Post-test", "pt"):
                dy, va = 1.35, "bottom"
            else:
                dy, va = 1.05, "bottom"
            ax.text(xx + dx, yy + dy, f"{yy:.1f}%\n(n={n})", color=COLORS[g],
                    ha="center", va=va, fontsize=7)
    ax.set_xticks([0, 1], ["Baseline", "Post-test"])
    ax.set_xlim(-.15, 1.15)
    ax.set_ylim(74, 90)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy before and after explanation training")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", visible=False)
    return savefig(fig, "fig1_main_accuracy")


def plot_main_forest(contrast_df):
    order = ["PT - Control", "PT - Plain", "Plain - Control"]
    z = contrast_df.set_index("contrast").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    y = np.arange(len(z))[::-1]
    est, lo, hi = z.estimate.to_numpy()*100, z.ci_low.to_numpy()*100, z.ci_high.to_numpy()*100
    ax.errorbar(est, y, xerr=[est-lo, hi-est], fmt="o", color="#333333", capsize=3, lw=1.5)
    ax.axvline(0, color="#777777", lw=1, ls="--")
    ax.set_yticks(y, z.contrast)
    ax.set_xlabel("Difference in accuracy improvement (percentage points)")
    ax.set_title("Direct between-condition contrasts")
    for xx, yy, l, h, p in zip(est, y, lo, hi, z.p):
        ax.text(max(h, xx)+.5, yy, f"{xx:+.1f} [{l:+.1f}, {h:+.1f}], p={p:.3f}", va="center", fontsize=7)
    ax.set_xlim(min(lo)-2, max(hi)+8)
    ax.grid(axis="y", visible=False)
    return savefig(fig, "fig2_main_contrasts")


def plot_age(age_summary, age_model, age_curve):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    levels = ["<60", "60+"]
    base_x = np.arange(2)
    offsets = {"control": -.22, "plain": 0, "pt": .22}
    for g in GROUPS:
        z = age_summary[age_summary.group.eq(g)].set_index("level").loc[levels]
        y, lo, hi = z.gain.to_numpy()*100, z.gain_ci_low.to_numpy()*100, z.gain_ci_high.to_numpy()*100
        x = base_x + offsets[g]
        ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="o", capsize=3, color=COLORS[g], label=LABELS[g])
        for xx, yy, n in zip(x, y, z.n):
            ax.text(xx, yy + (1.1 if yy >= 0 else -1.3), f"n={n}", ha="center",
                    va="bottom" if yy >= 0 else "top", fontsize=6.5, color=COLORS[g])
    ax.axhline(0, color="#777777", lw=1, ls="--")
    ax.set_xticks(base_x, ["Age <60", "Age 60+"])
    ax.set_ylabel("Within-person accuracy gain (pp)")
    ax.set_title("A. Descriptive gain by age group")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    for contrast, color, label in [("PT - Control", COLORS["pt"], "PT - Control"),
                                    ("PT - Plain", "#7A5195", "PT - Plain")]:
        z = age_curve[age_curve.contrast.eq(contrast)].sort_values("age")
        ax.plot(z.age, z.estimate*100, color=color, label=label, lw=2)
        ax.fill_between(z.age, z.ci_low*100, z.ci_high*100, color=color, alpha=.15)
    ax.axhline(0, color="#777777", lw=1, ls="--")
    ax.axvline(60, color="#999999", lw=.8, ls=":")
    ax.set_xlabel("Age")
    ax.set_ylabel("Model-based difference in improvement (pp)")
    ax.set_title("B. Continuous age moderation")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(w_pad=2)
    return savefig(fig, "fig3_age_moderation")


def plot_education(edu_summary, edu_model):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    levels = ["Bachelor's+", "No bachelor's"]
    base_x = np.arange(2)
    offsets = {"control": -.22, "plain": 0, "pt": .22}
    ax = axes[0]
    for g in GROUPS:
        z = edu_summary[edu_summary.group.eq(g)].set_index("level").loc[levels]
        y, lo, hi = z.gain.to_numpy()*100, z.gain_ci_low.to_numpy()*100, z.gain_ci_high.to_numpy()*100
        x = base_x + offsets[g]
        ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="o", capsize=3, color=COLORS[g], label=LABELS[g])
        for xx, yy, n in zip(x, y, z.n):
            ax.text(xx, yy + (1.0 if yy >= 0 else -1.2), f"n={n}", ha="center",
                    va="bottom" if yy >= 0 else "top", fontsize=6.5, color=COLORS[g])
    ax.axhline(0, color="#777777", lw=1, ls="--")
    ax.set_xticks(base_x, ["Bachelor's+", "No bachelor's"])
    ax.set_ylabel("Within-person accuracy gain (pp)")
    ax.set_title("A. Descriptive gain by education")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    sub = edu_model[edu_model.contrast.isin(["PT - Control", "PT - Plain"])].copy()
    offsets2 = {"PT - Control": -.08, "PT - Plain": .08}
    colors2 = {"PT - Control": COLORS["pt"], "PT - Plain": "#7A5195"}
    for contrast in ["PT - Control", "PT - Plain"]:
        z = sub[sub.contrast.eq(contrast)].set_index("level").loc[levels]
        x = base_x + offsets2[contrast]
        y, lo, hi = z.estimate.to_numpy()*100, z.ci_low.to_numpy()*100, z.ci_high.to_numpy()*100
        ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="o", capsize=3, color=colors2[contrast], label=contrast)
    ax.axhline(0, color="#777777", lw=1, ls="--")
    ax.set_xticks(base_x, ["Bachelor's+", "No bachelor's"])
    ax.set_ylabel("Model-based difference in improvement (pp)")
    ax.set_title("B. Education-specific treatment effects")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(w_pad=2)
    return savefig(fig, "fig4_education_moderation")


def plot_secondary(sec):
    metrics = [("accuracy", "Accuracy gain"), ("fpr", "FPR reduction"), ("fnr", "FNR reduction")]
    contrasts_order = ["PT - Control", "PT - Plain", "Plain - Control"]
    rows = []
    for metric, label in metrics:
        z = sec[sec.metric.eq(metric)].copy()
        if metric in ["fpr", "fnr"]:
            z[["estimate", "ci_low", "ci_high"]] *= -1
            lo = z.ci_low.copy(); z["ci_low"] = z.ci_high; z["ci_high"] = lo
        z["outcome"] = label
        rows.append(z)
    d = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    outcome_y = {"Accuracy gain": 2, "FPR reduction": 1, "FNR reduction": 0}
    offsets = {"PT - Control": .18, "PT - Plain": 0, "Plain - Control": -.18}
    c = {"PT - Control": COLORS["pt"], "PT - Plain": "#7A5195", "Plain - Control": COLORS["plain"]}
    for contrast in contrasts_order:
        z = d[d.contrast.eq(contrast)]
        y = np.array([outcome_y[x] for x in z.outcome]) + offsets[contrast]
        est, lo, hi = z.estimate.to_numpy()*100, z.ci_low.to_numpy()*100, z.ci_high.to_numpy()*100
        ax.errorbar(est, y, xerr=[est-lo, hi-est], fmt="o", capsize=3, color=c[contrast], label=contrast)
    ax.axvline(0, color="#777777", lw=1, ls="--")
    ax.set_yticks([0,1,2], ["FNR reduction", "FPR reduction", "Accuracy gain"])
    ax.set_xlabel("Difference in improvement (percentage points; positive is better)")
    ax.set_title("Secondary security outcomes")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
    ax.grid(axis="y", visible=False)
    return savefig(fig, "fig5_secondary_outcomes")


def plot_preference(pref):
    pct = pref.div(pref.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    left = np.zeros(len(pct))
    for p in ["control", "plain", "pt"]:
        vals = pct[p].to_numpy()
        ax.barh(np.arange(len(pct)), vals, left=left, color=COLORS[p], label=LABELS[p])
        for i, (l, v) in enumerate(zip(left, vals)):
            if v >= 8:
                ax.text(l + v/2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
        left += vals
    ax.set_yticks(np.arange(len(pct)), [LABELS[g] for g in pct.index])
    ax.set_xlabel("Preferred explanation (%)")
    ax.set_title("Explanation preference depends on prior exposure", pad=38)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.01))
    ax.set_xlim(0,100)
    ax.grid(axis="y", visible=False)
    return savefig(fig, "fig6_preference_by_assignment")


def fmt_p(p):
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0")


def build_pdf(results, figures):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
        KeepTogether,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.2, leading=10.5, spaceAfter=4))
    styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontSize=7.5, leading=9,
                              textColor=colors.HexColor("#444444"), spaceBefore=3, spaceAfter=8))
    styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=9, leading=12,
                              backColor=colors.HexColor("#EEF5F2"), borderColor=colors.HexColor("#54A24B"),
                              borderWidth=.8, borderPadding=8, spaceAfter=10))
    doc = SimpleDocTemplate(str(PDF_OUT), pagesize=letter, rightMargin=.58*inch, leftMargin=.58*inch,
                            topMargin=.55*inch, bottomMargin=.55*inch, title="Scam User Study Re-analysis")
    story = []
    story.append(Paragraph("Scam User Study Re-analysis", styles["Title"]))
    story.append(Paragraph("Participant- and message-aware treatment effects, age, education, and robustness", styles["Heading2"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Bottom line.</b> The PT arm improved by 4.8 percentage points within participants. "
        "The direct PT-versus-Control gain was +5.4 points (95% CI -0.3 to 11.0; p=.062), "
        "and PT-versus-Plain was +3.1 points (95% CI -2.6 to 8.8; p=.288). "
        "The data support suggestive benefit over alert-only feedback, but not a reliable average advantage over plain prose.",
        styles["Callout"]))
    story.append(Paragraph("Study audit", styles["Heading2"]))
    audit_data = [
        ["Participants", "Control", "Plain", "PT", "Evaluation trials"],
        ["196 complete", "66", "65", "65", "3,136 (16/person)"],
    ]
    tbl = Table(audit_data, colWidths=[1.35*inch, .75*inch, .75*inch, .75*inch, 1.45*inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E6EEF5")),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#B8C4CE")),
        ("ALIGN", (1,0), (-1,-1), "CENTER"),
        ("FONTSIZE", (0,0), (-1,-1), 8.5),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "All complete participants had eight baseline, ten training, and eight post-test trials. "
        "Stimulus order was randomized: all 196 baseline sequences and all 196 post-test sequences were unique. "
        "Button order was balanced (102 versus 94). Nine participants completed in under five minutes; excluding them did not change the conclusion. "
        "Four post-test trials repeated a message seen during training, and removing those trials slightly weakened PT-versus-Control (p=.074).",
        styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("1. Primary treatment effect", styles["Heading1"]))
    story.append(Image(str(figures["main_accuracy"]), width=6.3*inch, height=3.9*inch))
    story.append(Paragraph(
        "Figure 1. Participant-level mean accuracy with 95% confidence intervals. The within-PT improvement is visible, "
        "but causal interpretation requires the direct change contrasts below.", styles["Caption"]))
    story.append(Image(str(figures["main_forest"]), width=6.3*inch, height=3.2*inch))
    story.append(Paragraph(
        "Figure 2. Direct differences in pre-to-post improvement. Holm-adjusted p-values are .186, .575, and .575 for PT-Control, PT-Plain, and Plain-Control, respectively.",
        styles["Caption"]))
    story.append(Paragraph(
        "A trial-level logistic model with participant and message two-way clustered standard errors produced OR=1.46 "
        "for PT-versus-Control (95% CI 1.01-2.13; p=.045), but PT-versus-Plain remained non-significant "
        "(OR=1.23; 95% CI 0.79-1.90; p=.366). Because the PT-Control conclusion crosses .05 across defensible specifications, "
        "the result should be described as suggestive and model-sensitive.", styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("2. Age heterogeneity", styles["Heading1"]))
    story.append(Image(str(figures["age"]), width=7.0*inch, height=3.0*inch))
    age_int = results["age_interactions"]
    story.append(Paragraph(
        f"Figure 3. The left panel uses the study's existing age-60 threshold. The right panel uses age continuously. "
        f"The formal change in PT-versus-Control per 10 years was OR={age_int['pt_vs_control']['odds_ratio']:.2f} "
        f"(p={fmt_p(age_int['pt_vs_control']['p'])}); for PT-versus-Plain it was OR={age_int['pt_vs_plain']['odds_ratio']:.2f} "
        f"(p={fmt_p(age_int['pt_vs_plain']['p'])}).", styles["Caption"]))
    story.append(Paragraph(
        "The age result does not support the claim that PT particularly helps older adults. Participants aged 60+ in the PT arm began at 87.5% accuracy, "
        "versus 77.2% among younger PT participants, leaving little room for improvement. Their observed PT gain was -0.9 points, compared with +6.4 points below age 60. "
        "This is a ceiling-affected, exploratory subgroup with only 14 older PT participants. The defensible conclusion is that no age-specific PT benefit was established.",
        styles["Small"]))
    age_adj = results["baseline_adjusted_age60"]["pt_vs_control"]
    story.append(Paragraph(
        f"A baseline-adjusted post-test model, allowing each condition its own baseline-accuracy slope, reduced the age-60 interaction to "
        f"OR={age_adj['odds_ratio']:.2f} (95% CI {age_adj['or_ci_low']:.2f}-{age_adj['or_ci_high']:.2f}; "
        f"p={fmt_p(age_adj['p'])}). This loss of significance is consistent with the visible baseline imbalance and makes a harmful-age interaction an unsafe claim.",
        styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("3. Education heterogeneity", styles["Heading1"]))
    story.append(Image(str(figures["education"]), width=7.0*inch, height=3.0*inch))
    edu_int = results["education_interactions"]
    story.append(Paragraph(
        f"Figure 4. Low education is defined as no bachelor's degree (high school or college), yielding balanced cells: 29 Control, 29 Plain, and 30 PT. "
        f"The education interaction was not significant for PT-versus-Control (OR={edu_int['pt_vs_control']['odds_ratio']:.2f}, p={fmt_p(edu_int['pt_vs_control']['p'])}) "
        f"or PT-versus-Plain (OR={edu_int['pt_vs_plain']['odds_ratio']:.2f}, p={fmt_p(edu_int['pt_vs_plain']['p'])}).",
        styles["Caption"]))
    story.append(Paragraph(
        "PT produced similar raw gains among participants without a bachelor's degree (+5.0 points) and those with a bachelor's or graduate degree (+4.6 points). "
        "Plain explanations improved the higher-education subgroup (+4.2 points) but not the lower-education subgroup (-1.3 points). "
        "The PT-versus-Plain contrast was therefore larger for lower education, but its confidence interval includes zero. "
        "The useful claim is robustness: there is no evidence that PT loses effectiveness among lower-education participants.", styles["Small"]))
    edu_adj = results["baseline_adjusted_education"]
    story.append(Paragraph(
        f"After baseline adjustment, the education interaction remained null for PT-versus-Control "
        f"(OR={edu_adj['pt_vs_control']['odds_ratio']:.2f}, p={fmt_p(edu_adj['pt_vs_control']['p'])}) and was suggestive, not significant, for "
        f"PT-versus-Plain (OR={edu_adj['pt_vs_plain']['odds_ratio']:.2f}, p={fmt_p(edu_adj['pt_vs_plain']['p'])}). "
        f"Plain-versus-Control was attenuated to p={fmt_p(edu_adj['plain_vs_control']['p'])}.", styles["Small"]))
    story.append(PageBreak())

    story.append(Paragraph("4. Security outcomes and preference", styles["Heading1"]))
    story.append(Image(str(figures["secondary"]), width=6.7*inch, height=3.45*inch))
    story.append(Paragraph(
        "Figure 5. Positive values indicate greater improvement. Error-type estimates are imprecise because each phase contains only four scam and four ham messages per participant. "
        "FPR and FNR should remain secondary outcomes.", styles["Caption"]))
    story.append(Image(str(figures["preference"]), width=6.2*inch, height=3.2*inch))
    story.append(Paragraph(
        "Figure 6. PT was selected by 60.2% overall, but preference depended on assigned exposure. Display position was balanced and showed no detectable position bias (p=.591). "
        "The preference result should be reported as exposure-dependent rather than independent validation of PT quality.", styles["Caption"]))
    story.append(PageBreak())

    story.append(Paragraph("5. Recommended paper claims", styles["Heading1"]))
    story.append(Paragraph(
        "<b>Primary claim:</b> PT-based feedback increased participants' scam-detection accuracy by 4.8 percentage points relative to baseline and showed suggestive benefit over label-only feedback. "
        "Its average advantage over plain-language explanations was not statistically reliable.", styles["BodyText"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Education claim:</b> The PT gain was comparable for participants with and without a bachelor's degree. The data show no evidence that PT is less effective for lower-education users, although the subgroup analysis is exploratory.", styles["BodyText"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Age claim:</b> The study did not establish a PT-specific benefit for older adults. The older PT subgroup was small and had substantially higher baseline accuracy, producing a ceiling effect.", styles["BodyText"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Do not claim:</b> PT explanations significantly outperform plain explanations, PT especially benefits older adults, or subjective preference independently validates PT effectiveness.", styles["BodyText"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Analysis and reporting notes", styles["Heading2"]))
    story.append(Paragraph(
        "Accuracy should be the sole primary behavioral outcome. F1, FPR, FNR, confidence, calibration, reaction time, demographics, and preference should be labeled secondary or exploratory. "
        "The additive ANCOVA in the original analysis should not be used because its homogeneity-of-slopes assumption is violated. "
        "The archive does not contain the complete training stimuli or complete PT-category annotations, so participant-specific technique-transfer analysis could not be completed from the supplied files.",
        styles["Small"]))

    def footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(.58*inch, .3*inch, "Scam user study re-analysis")
        canvas.drawRightString(7.92*inch, .3*inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    setup_dirs(); paper_style()
    raw, trials, audit = prepare()
    demos = extract_demographics(raw)
    subj = subject_table(trials).merge(demos, on=["subject", "group"], how="left")
    subj["old60"] = subj.age.ge(60).astype(int)
    subj["old65"] = subj.age.ge(65).astype(int)
    subj["lowedu"] = subj.education.isin(["highschool", "college"]).astype(int)
    subj["hsonly"] = subj.education.eq("highschool").astype(int)
    age_mean = float(subj.age.mean())
    trials = trials.merge(demos, on=["subject", "group"], how="left")
    trials = trials.merge(subj[["subject", "group", "baseline_acc"]], on=["subject", "group"], how="left")
    trials["old60"] = trials.age.ge(60).astype(int)
    trials["old65"] = trials.age.ge(65).astype(int)
    trials["lowedu"] = trials.education.isin(["highschool", "college"]).astype(int)
    trials["hsonly"] = trials.education.eq("highschool").astype(int)
    trials["age10"] = (trials.age - age_mean) / 10

    phase_df = phase_summary(subj)
    main_contrasts = main_gain_contrasts(subj)
    main_desc = subj.groupby("group").agg(n=("subject","size"), baseline=("baseline_acc","mean"),
                                           testing=("testing_acc","mean"), gain=("gain","mean"),
                                           gain_sd=("gain","std")).reset_index()
    beta, cov, names = logistic_two_way(trials)
    main_trial = contrasts(beta, cov, names, True)

    age_summary = subgroup_summary(subj, "old60", "Age 60", {0:"<60", 1:"60+"})
    age_gain = subgroup_gain_contrasts(subj, "old60", "Age 60", {0:"<60", 1:"60+"})
    old_model, old_interactions, _ = modifier_model_results(
        trials, "old60", "Age 60", [("<60",0), ("60+",1)])
    age_grid = list(range(20, 82, 2))
    age_values = [(str(a), (a-age_mean)/10) for a in age_grid]
    age_model, age_interactions, age_fit = modifier_model_results(trials, "age10", "Age continuous", age_values)
    age_model["age"] = age_model.level.astype(int)
    age_curve = age_model[age_model.contrast.isin(["PT - Control", "PT - Plain"])].copy()

    edu_summary = subgroup_summary(subj, "lowedu", "Education", {0:"Bachelor's+", 1:"No bachelor's"})
    edu_gain = subgroup_gain_contrasts(subj, "lowedu", "Education", {0:"Bachelor's+", 1:"No bachelor's"})
    edu_model, edu_interactions, _ = modifier_model_results(
        trials, "lowedu", "Education", [("Bachelor's+",0), ("No bachelor's",1)])
    hs_model, hs_interactions, _ = modifier_model_results(
        trials, "hsonly", "High school only", [("More than high school",0), ("High school only",1)])
    old65_model, old65_interactions, _ = modifier_model_results(
        trials, "old65", "Age 65", [("<65",0), ("65+",1)])
    age60_adjusted_table, age60_adjusted = baseline_adjusted_post_model(trials, "old60")
    age_adjusted_table, age_adjusted = baseline_adjusted_post_model(trials, "age10")
    edu_adjusted_table, edu_adjusted = baseline_adjusted_post_model(trials, "lowedu")

    subgroup_interactions = []
    for mod, label in [("old60","Age 60+"),("lowedu","No bachelor's")]:
        for a,b in [("pt","control"),("pt","plain"),("plain","control")]:
            r = four_cell_interaction(subj, mod, a, b)
            subgroup_interactions.append({"modifier":label,"contrast":f"{LABELS[a]} - {LABELS[b]}",**r})
    subgroup_interactions = pd.DataFrame(subgroup_interactions)

    secondary = secondary_metrics(trials)
    preference = preference_table(raw)

    phase_df.to_csv(TABLE / "main_phase_accuracy.csv", index=False)
    main_desc.to_csv(TABLE / "main_descriptive.csv", index=False)
    main_contrasts.to_csv(TABLE / "main_gain_contrasts.csv", index=False)
    age_summary.to_csv(TABLE / "age_subgroup_descriptive.csv", index=False)
    age_gain.to_csv(TABLE / "age_subgroup_contrasts.csv", index=False)
    age_model.to_csv(TABLE / "age_continuous_model_effects.csv", index=False)
    old_model.to_csv(TABLE / "age60_model_effects.csv", index=False)
    edu_summary.to_csv(TABLE / "education_subgroup_descriptive.csv", index=False)
    edu_gain.to_csv(TABLE / "education_subgroup_contrasts.csv", index=False)
    edu_model.to_csv(TABLE / "education_model_effects.csv", index=False)
    hs_model.to_csv(TABLE / "highschool_only_sensitivity.csv", index=False)
    old65_model.to_csv(TABLE / "age65_sensitivity.csv", index=False)
    age60_adjusted_table.to_csv(TABLE / "age60_baseline_adjusted_post.csv", index=False)
    age_adjusted_table.to_csv(TABLE / "age_continuous_baseline_adjusted_post.csv", index=False)
    edu_adjusted_table.to_csv(TABLE / "education_baseline_adjusted_post.csv", index=False)
    subgroup_interactions.to_csv(TABLE / "subgroup_gain_interactions.csv", index=False)
    secondary.to_csv(TABLE / "secondary_outcome_contrasts.csv", index=False)
    preference.to_csv(TABLE / "preference_counts.csv")

    figures = {}
    figures["main_accuracy"] = plot_main_accuracy(phase_df)[0]
    figures["main_forest"] = plot_main_forest(main_contrasts)[0]
    figures["age"] = plot_age(age_summary, age_model, age_curve)[0]
    figures["education"] = plot_education(edu_summary, edu_model)[0]
    figures["secondary"] = plot_secondary(secondary)[0]
    figures["preference"] = plot_preference(preference)[0]

    results = {
        "sample": {"n": int(len(subj)), "groups": subj.groupby("group").size().to_dict(),
                   "age60_counts": subj.groupby(["group","old60"]).size().to_dict(),
                   "lowedu_counts": subj.groupby(["group","lowedu"]).size().to_dict()},
        "main_trial_level_two_way": main_trial,
        "age_interactions": age_interactions,
        "old60_interactions": old_interactions,
        "old65_interactions": old65_interactions,
        "education_interactions": edu_interactions,
        "highschool_only_interactions": hs_interactions,
        "baseline_adjusted_age60": age60_adjusted,
        "baseline_adjusted_age_continuous": age_adjusted,
        "baseline_adjusted_education": edu_adjusted,
        "participant_gain_interactions": subgroup_interactions.to_dict("records"),
    }
    (OUT / "model_results.json").write_text(json.dumps(py(results), indent=2))
    build_pdf(results, figures)

    readme = f"""# Scam user study re-analysis

This bundle contains a participant- and message-aware re-analysis of the supplied user-study data.

## Primary estimand

The primary behavioral outcome is trial-level correctness. The primary contrasts are the pre-to-post change for PT versus Control and PT versus Plain. Trial-level models use participant and message two-way clustered standard errors. Participant-level gain contrasts are included as a transparent randomization-aligned robustness analysis.

## Demographic analyses

- Older adults: age 60+ follows the threshold already present in the supplied analysis code. Age is also modeled continuously per 10-year increment. `age_deep_dive.py` adds restricted cubic splines, threshold specification curves, participant-level randomization inference, and ceiling diagnostics. Age 65+ is a sparse sensitivity analysis.
- Lower education: no bachelor's degree (high school or college) is the primary definition. High-school-only is a sparse sensitivity analysis.
- All demographic analyses are exploratory because the original design was not powered for subgroup interactions.

## Accessibility analysis

`accessibility_analysis.py` jointly analyzes age, education, and initial scam-recognition proficiency. Baseline proficiency is modeled continuously in formal tests and displayed descriptively as 0-6/8, 7/8, and 8/8. The joint model prevents apparent heterogeneity along one accessibility axis from being attributed to another.

## Privacy

No raw participant identifiers or row-level data are included in this bundle.

## Files

- `figures/`: paper-ready PNG and vector PDF figures.
- `tables/`: aggregate descriptive and model-result tables.
- `model_results.json`: compact model outputs.
- `paper_reanalysis.py`, `analysis_review.py`, `age_deep_dive.py`, and `accessibility_analysis.py`: analysis code.
- `user_study_reanalysis_report.pdf`: concise interpretation and paper-safe claims.
- `age_robustness_addendum.pdf`: nonlinear age analysis and paper-ready interpretation.
- `accessibility_analysis_report.pdf`: unified age, education, and baseline-proficiency analysis.

The bundle deliberately excludes raw row-level data and participant identifiers. The scripts read the study export from `user_study/user_study_data/` when rerun.
"""
    (OUT / "README.md").write_text(readme)
    (OUT / "requirements.txt").write_text(
        "matplotlib\nnumpy\npandas\nreportlab\nscipy\n"
    )
    print(json.dumps({"pdf": str(PDF_OUT), "out": str(OUT), "results": py(results)}, indent=2))


if __name__ == "__main__":
    main()
