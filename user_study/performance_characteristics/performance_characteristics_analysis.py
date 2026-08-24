from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

import config.viz_config as viz_config
from .analysis_review import (
    RESULTS_DIR, prepare, extract_demographics, subject_table, two_way_cluster_cov,
    ols_hc3, welch_contrast, holm, py,
)
from .age_deep_dive import make_rcs_spec, rcs_transform, fit_logit, mean_ci


OUT = RESULTS_DIR / "performance_characteristics"
FIG = OUT / "figures"
TABLE = OUT / "tables"
COLORS = {"control": "#4C78A8", "plain": "#F58518", "pt": "#54A24B"}
LABELS = {"control": "Control", "plain": "Plain", "pt": "PT"}
GROUPS = ["control", "plain", "pt"]


def setup():
    for p in [OUT, FIG, TABLE]:
        p.mkdir(parents=True, exist_ok=True)
    # Shared paper style (it registers the Times-compatible serif stack);
    # constrained_layout off because these figures call subplots_adjust().
    viz_config.set_paper_style(constrained_layout=False)
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": .65,
        "axes.grid": True,
        "grid.alpha": .18,
        "grid.linewidth": .5,
    })


def savefig(fig, stem):
    pdf = FIG / f"{stem}.pdf"
    viz_config.save_fig(pdf, fig=fig, facecolor="white")
    plt.close(fig)
    return pdf


def prepare_data():
    raw, trials, _ = prepare()
    demos = extract_demographics(raw)
    subj = subject_table(trials).merge(demos, on=["subject", "group"], how="left")
    subj["lowedu"] = subj.education.isin(["highschool", "college"]).astype(int)
    subj["baseline_correct"] = np.rint(subj.baseline_acc * 8).astype(int)
    subj["baseline_band"] = pd.cut(
        subj.baseline_correct, [-1, 6, 7, 8], labels=["0-6/8", "7/8", "8/8"]
    )
    trials = trials.merge(demos, on=["subject", "group"], how="left")
    trials = trials.merge(
        subj[["subject", "group", "baseline_acc", "lowedu", "baseline_correct", "baseline_band"]],
        on=["subject", "group"], how="left",
    )
    return raw, trials, subj


def joint_design(d, basis, baseline_mean):
    plain = d.group.eq("plain").astype(float).to_numpy()
    pt = d.group.eq("pt").astype(float).to_numpy()
    scam = d.true_label.astype(float).to_numpy()
    base = d.baseline_acc.to_numpy(float) - baseline_mean
    low = d.lowedu.to_numpy(float)
    columns = {
        "intercept": np.ones(len(d)), "plain": plain, "pt": pt,
        "true_label": scam,
        "plain_true_label": plain * scam,
        "pt_true_label": pt * scam,
        "baseline": base, "plain_baseline": plain * base, "pt_baseline": pt * base,
        "lowedu": low, "plain_lowedu": plain * low, "pt_lowedu": pt * low,
    }
    for j in range(basis.shape[1]):
        b = basis[:, j]
        columns[f"age{j}"] = b
        columns[f"plain_age{j}"] = plain * b
        columns[f"pt_age{j}"] = pt * b
    return np.column_stack(list(columns.values())), list(columns)


def joint_row(names, group, basis, baseline_c, lowedu, true_label):
    plain, pt = float(group == "plain"), float(group == "pt")
    values = {
        "intercept": 1., "plain": plain, "pt": pt, "true_label": float(true_label),
        "plain_true_label": plain * float(true_label),
        "pt_true_label": pt * float(true_label),
        "baseline": baseline_c, "plain_baseline": plain * baseline_c,
        "pt_baseline": pt * baseline_c, "lowedu": lowedu,
        "plain_lowedu": plain * lowedu, "pt_lowedu": pt * lowedu,
    }
    for j, b in enumerate(basis):
        values[f"age{j}"] = b
        values[f"plain_age{j}"] = plain * b
        values[f"pt_age{j}"] = pt * b
    return np.array([values[name] for name in names], float)


def contrast(beta, cov, names, weights):
    c = np.zeros(len(names))
    for name, value in weights.items():
        c[names.index(name)] = value
    est = float(c @ beta); se = math.sqrt(max(0., float(c @ cov @ c)))
    return {"estimate": est, "se": se, "p": float(2 * stats.norm.sf(abs(est / se))),
            "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se}


def wald_test(beta, cov, names, weights):
    """Joint Wald test for a list of coefficient-weight dictionaries."""
    rows = []
    for row_weights in weights:
        c = np.zeros(len(names))
        for name, value in row_weights.items():
            c[names.index(name)] = value
        rows.append(c)
    c = np.vstack(rows)
    theta = c @ beta
    vc = c @ cov @ c.T
    stat = float(theta @ np.linalg.pinv(vc) @ theta)
    df = len(rows)
    return {"chi2": stat, "df": df, "p": float(stats.chi2.sf(stat, df))}


def vector_contrast(beta, cov, names, left, right=None, n_terms=3):
    weights = []
    for j in range(n_terms):
        row = {f"{left}{j}": 1.0}
        if right:
            row[f"{right}{j}"] = -1.0
        weights.append(row)
    return wald_test(beta, cov, names, weights)


def moderator_tests(beta, cov, names):
    """Omnibus moderator tests plus the two planned PT follow-ups."""
    omnibus = {
        "age": wald_test(
            beta, cov, names,
            [{f"plain_age{j}": 1.0} for j in range(3)]
            + [{f"pt_age{j}": 1.0} for j in range(3)],
        ),
        "education": wald_test(
            beta, cov, names,
            [{"plain_lowedu": 1.0}, {"pt_lowedu": 1.0}],
        ),
        "baseline": wald_test(
            beta, cov, names,
            [{"plain_baseline": 1.0}, {"pt_baseline": 1.0}],
        ),
    }
    adjusted = holm([omnibus[axis]["p"] for axis in ["age", "education", "baseline"]])
    for axis, p_holm in zip(["age", "education", "baseline"], adjusted):
        omnibus[axis]["holm_p"] = p_holm

    followups = {
        "age_pt_control": vector_contrast(beta, cov, names, "pt_age"),
        "age_pt_plain": vector_contrast(beta, cov, names, "pt_age", "plain_age"),
        "age_plain_control": vector_contrast(beta, cov, names, "plain_age"),
        "education_pt_control": contrast(beta, cov, names, {"pt_lowedu": 1}),
        "education_pt_plain": contrast(
            beta, cov, names, {"pt_lowedu": 1, "plain_lowedu": -1}
        ),
        "education_plain_control": contrast(
            beta, cov, names, {"plain_lowedu": 1}
        ),
        "baseline_pt_control": contrast(beta, cov, names, {"pt_baseline": 1}),
        "baseline_pt_plain": contrast(
            beta, cov, names, {"pt_baseline": 1, "plain_baseline": -1}
        ),
        "baseline_plain_control": contrast(
            beta, cov, names, {"plain_baseline": 1}
        ),
    }
    for axis in ["age", "education", "baseline"]:
        keys = [
            f"{axis}_pt_control",
            f"{axis}_pt_plain",
            f"{axis}_plain_control",
        ]
        adjusted = holm([followups[key]["p"] for key in keys])
        for key, p_holm in zip(keys, adjusted):
            followups[key]["holm_p"] = p_holm
    return {"omnibus": omnibus, "followups": followups}


def fit_joint_trial_model(trials, subj, spec):
    d = trials[trials.post.eq(1)].copy()
    baseline_mean = float(subj.baseline_acc.mean())
    basis = rcs_transform(d.age.to_numpy(), spec)
    x, names = joint_design(d, basis, baseline_mean)
    beta, cov = fit_logit(x, d.correct_calc.to_numpy(float),
                          d.subject.to_numpy(), d.message_id.to_numpy())
    tests = moderator_tests(beta, cov, names)
    tests["condition_by_message_class"] = wald_test(
        beta, cov, names,
        [{"plain_true_label": 1.0}, {"pt_true_label": 1.0}],
    )
    return beta, cov, names, tests, baseline_mean


def fit_joint_participant_model(subj, spec):
    basis = rcs_transform(subj.age.to_numpy(), spec)
    plain = subj.group.eq("plain").astype(float).to_numpy()
    pt = subj.group.eq("pt").astype(float).to_numpy()
    base = subj.baseline_acc.to_numpy(float) - subj.baseline_acc.mean()
    low = subj.lowedu.to_numpy(float)
    columns = {
        "intercept": np.ones(len(subj)), "plain": plain, "pt": pt,
        "baseline": base, "plain_baseline": plain * base, "pt_baseline": pt * base,
        "lowedu": low, "plain_lowedu": plain * low, "pt_lowedu": pt * low,
    }
    for j in range(basis.shape[1]):
        b = basis[:, j]
        columns[f"age{j}"] = b
        columns[f"plain_age{j}"] = plain * b
        columns[f"pt_age{j}"] = pt * b
    names = list(columns); x = np.column_stack(list(columns.values()))
    beta, cov = ols_hc3(x, subj.testing_acc.to_numpy(float))
    tests = moderator_tests(beta, cov, names)
    return tests


def standardized_effect(beta, cov, names, subj, spec, baseline_mean,
                        group, reference, override_axis, override_value):
    total = 0.; grad = np.zeros(len(beta)); n_terms = 0
    for _, person in subj.iterrows():
        age = override_value if override_axis == "age" else person.age
        baseline = override_value / 8 if override_axis == "baseline" else person.baseline_acc
        lowedu = override_value if override_axis == "education" else person.lowedu
        basis = rcs_transform(np.array([age]), spec)[0]
        for true_label in [0, 1]:
            for g, sign in [(group, 1), (reference, -1)]:
                row = joint_row(names, g, basis, baseline - baseline_mean, lowedu, true_label)
                p = float(expit(row @ beta))
                total += sign * p
                grad += sign * p * (1 - p) * row
            n_terms += 1
    total /= n_terms; grad /= n_terms
    se = math.sqrt(max(0., float(grad @ cov @ grad)))
    return {"estimate": total, "se": se, "ci_low": total - 1.96 * se,
            "ci_high": total + 1.96 * se,
            "p": float(2 * stats.norm.sf(abs(total / se)))}


def standardized_curves(beta, cov, names, subj, spec, baseline_mean):
    rows = []
    axes = {
        "age": list(range(20, 82, 2)),
        "education": [0, 1],
        "baseline": [4, 5, 6, 7, 8],
    }
    for axis, values in axes.items():
        for value in values:
            for group, reference in [
                ("pt", "control"),
                ("pt", "plain"),
                ("plain", "control"),
            ]:
                result = standardized_effect(beta, cov, names, subj, spec, baseline_mean,
                                             group, reference, axis, value)
                rows.append({"axis": axis, "value": value,
                             "level": ("Bachelor's+" if value == 0 else "No bachelor's")
                                      if axis == "education" else str(value),
                             "contrast": f"{LABELS[group]} - {LABELS[reference]}", **result})
    return pd.DataFrame(rows)


def baseline_band_tables(subj):
    rows, contrasts = [], []
    for band in ["0-6/8", "7/8", "8/8"]:
        z = subj[subj.baseline_band.astype(str).eq(band)]
        for group in GROUPS:
            q = z[z.group.eq(group)]
            mean, lo, hi, n = mean_ci(q.gain)
            rows.append({"baseline_band": band, "group": group, "n": n,
                         "mean_gain": mean, "ci_low": lo, "ci_high": hi,
                         "baseline": q.baseline_acc.mean(), "post": q.testing_acc.mean()})
        for a, b in [("pt", "control"), ("pt", "plain"), ("plain", "control")]:
            r = welch_contrast(z[z.group.eq(a)].gain, z[z.group.eq(b)].gain)
            contrasts.append({"baseline_band": band, "contrast": f"{LABELS[a]} - {LABELS[b]}",
                              "estimate": r["diff"], "ci_low": r["ci95"][0],
                              "ci_high": r["ci95"][1], "p": r["p"]})
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def characteristic_gain_table(subj):
    """Descriptive participant-level gains for consistent categorical panels."""
    d = subj.copy()
    d["age_band"] = pd.cut(
        d.age, [18, 35, 55, np.inf], labels=["19-35", "36-55", "56+"],
        include_lowest=True,
    )
    d["education_band"] = np.where(d.lowedu.eq(1), "No bachelor's", "Bachelor's+")
    rows = []
    specifications = [
        ("age", "age_band", ["19-35", "36-55", "56+"]),
        ("education", "education_band", ["Bachelor's+", "No bachelor's"]),
        ("baseline", "baseline_band", ["0-6/8", "7/8", "8/8"]),
    ]
    for axis, column, levels in specifications:
        for level in levels:
            z = d[d[column].astype(str).eq(level)]
            for group in GROUPS:
                q = z[z.group.eq(group)]
                mean, lo, hi, n = mean_ci(q.gain)
                rows.append({
                    "axis": axis, "level": level, "group": group, "n": n,
                    "mean_gain": mean, "ci_low": lo, "ci_high": hi,
                })
    return pd.DataFrame(rows)


def plot_characteristic_gains(gain_summary):
    """Consistent descriptive gains across age, education, and proficiency."""
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.3), sharey=True)
    panels = [
        ("age", "A. Age", ["19-35", "36-55", "56+"],
         ["19-35", "36-55", "56+"]),
        ("education", "B. Education", ["Bachelor's+", "No bachelor's"],
         ["Bachelor's+", "No bachelor's"]),
        ("baseline", "C. Baseline proficiency", ["0-6/8", "7/8", "8/8"],
         ["At least 2 errors\n(0-6/8)", "1 error\n(7/8)", "No errors\n(8/8)"]),
    ]
    offsets = {"control": -.19, "plain": 0, "pt": .19}
    for ax, (axis, title, levels, tick_labels) in zip(axes, panels):
        base_x = np.arange(len(levels))
        for group in GROUPS:
            z = (
                gain_summary[(gain_summary.axis.eq(axis)) & (gain_summary.group.eq(group))]
                .set_index("level").loc[levels]
            )
            x = base_x + offsets[group]
            est = z.mean_gain.to_numpy() * 100
            lo = z.ci_low.to_numpy() * 100
            hi = z.ci_high.to_numpy() * 100
            ax.errorbar(
                x, est, yerr=[est - lo, hi - est], fmt="o", markersize=3.5,
                capsize=2.2, elinewidth=.9, color=COLORS[group], label=LABELS[group],
            )
            for xx, lower, n in zip(x, lo, z.n):
                ax.text(xx, lower - 1.2, f"{int(n)}", ha="center", va="top",
                        fontsize=6.5, color=COLORS[group])
        ax.axhline(0, color="#666666", ls="--", lw=.75)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.set_xticks(base_x, tick_labels)
        ax.set_ylim(-31, 26)
        ax.set_yticks([-30, -20, -10, 0, 10, 20])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Within-person accuracy gain (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, ncol=3, loc="lower center",
        bbox_to_anchor=(.5, 0.039), columnspacing=.9, handletextpad=.3,
    )
    fig.subplots_adjust(left=.075, right=.995, top=0.899, bottom=0.314, wspace=.16)
    return savefig(fig, "performance_characteristics_age_tertiles_counts_below_ci_legend_close_fresh2")


def fmt_p(p):
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0")


def test_rows(model, tests):
    omnibus = [
        {"model": model, "test": "omnibus", "moderator": axis, **result}
        for axis, result in tests["omnibus"].items()
    ]
    followups = [
        {"model": model, "test": "follow-up", "contrast": name, **result}
        for name, result in tests["followups"].items()
    ]
    return omnibus, followups


def main():
    setup()
    _, trials, subj = prepare_data()
    spec = make_rcs_spec(subj.age)
    beta, cov, names, trial_tests, baseline_mean = fit_joint_trial_model(trials, subj, spec)
    participant_tests = fit_joint_participant_model(subj, spec)
    curves = standardized_curves(beta, cov, names, subj, spec, baseline_mean)
    baseline_summary, baseline_contrasts = baseline_band_tables(subj)
    gain_summary = characteristic_gain_table(subj)

    non_ceiling_subj = subj[subj.baseline_correct.lt(8)].copy()
    non_ceiling_trials = trials[trials.subject.isin(non_ceiling_subj.subject)].copy()
    _, _, _, non_ceiling_trial_tests, _ = fit_joint_trial_model(
        non_ceiling_trials, non_ceiling_subj, spec
    )
    non_ceiling_participant_tests = fit_joint_participant_model(non_ceiling_subj, spec)

    curves.to_csv(TABLE / "accessibility_joint_standardized_effects.csv", index=False)
    baseline_summary.to_csv(TABLE / "baseline_proficiency_descriptive.csv", index=False)
    baseline_contrasts.to_csv(TABLE / "baseline_proficiency_contrasts.csv", index=False)
    gain_summary.to_csv(TABLE / "participant_characteristic_gains.csv", index=False)
    trial_omnibus, trial_followups = test_rows("trial_two_way_clustered", trial_tests)
    participant_omnibus, participant_followups = test_rows("participant_hc3", participant_tests)
    pd.DataFrame(trial_omnibus + participant_omnibus).to_csv(
        TABLE / "moderator_omnibus_tests.csv", index=False
    )
    pd.DataFrame(trial_followups + participant_followups).to_csv(
        TABLE / "moderator_followup_tests.csv", index=False
    )

    ceiling_rows = []
    for sample, model, tests in [
        ("all participants", "trial_two_way_clustered", trial_tests),
        ("all participants", "participant_hc3", participant_tests),
        ("exclude baseline 8/8", "trial_two_way_clustered", non_ceiling_trial_tests),
        ("exclude baseline 8/8", "participant_hc3", non_ceiling_participant_tests),
    ]:
        ceiling_rows.append({
            "sample": sample,
            "model": model,
            "n_participants": len(subj) if sample == "all participants" else len(non_ceiling_subj),
            "baseline_omnibus_p": tests["omnibus"]["baseline"]["p"],
            "baseline_omnibus_holm_p": tests["omnibus"]["baseline"]["holm_p"],
            "pt_control_p": tests["followups"]["baseline_pt_control"]["p"],
            "pt_control_holm_p": tests["followups"]["baseline_pt_control"]["holm_p"],
            "pt_plain_p": tests["followups"]["baseline_pt_plain"]["p"],
            "pt_plain_holm_p": tests["followups"]["baseline_pt_plain"]["holm_p"],
            "plain_control_p": tests["followups"]["baseline_plain_control"]["p"],
            "plain_control_holm_p": tests["followups"]["baseline_plain_control"]["holm_p"],
        })
    pd.DataFrame(ceiling_rows).to_csv(TABLE / "baseline_ceiling_sensitivity.csv", index=False)

    fig_grouped = plot_characteristic_gains(gain_summary)
    post = trials[trials.post.eq(1)].copy()
    results = {
        "sample_n": len(subj),
        "post_trial_n": len(post),
        "participant_clusters": int(post.subject.nunique()),
        "source_message_id_clusters": int(post.message_id.nunique()),
        "distinct_message_stimuli": int(post.message_text.nunique()),
        "age_knot_quantiles": [0.05, 0.35, 0.65, 0.95],
        "age_knots": list(map(float, spec["knots"])),
        "trial_tests": trial_tests,
        "participant_tests": participant_tests,
        "non_ceiling_trial_tests": non_ceiling_trial_tests,
        "non_ceiling_participant_tests": non_ceiling_participant_tests,
        "baseline_band_counts": baseline_summary[["baseline_band", "group", "n"]].to_dict("records"),
        "figures": [str(fig_grouped)],
    }
    result_path = OUT / "performance_characteristics_results_20260813_v3.json"
    result_path.write_text(json.dumps(py(results), indent=2))
    code_path = OUT / Path(__file__).name
    shutil.copy2(Path(__file__), code_path)
    print(json.dumps({
        "code": str(code_path),
        "figures": [str(fig_grouped)],
        "results": py(results),
    }, indent=2))


if __name__ == "__main__":
    main()
