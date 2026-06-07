"""Trial-level difference-in-differences tests for PT.

Primary estimand:
    (PT testing - PT baseline) - (comparison testing - comparison baseline)

The outcome is trial-level correctness. This avoids common-slope ANCOVA and
directly asks whether the pre/post change differs by between-subject condition.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM


DATA_DIR = Path("user_study/user_study_data")
OUTPUT_DIR = Path("user_study/results/did_trial_level_pt")
INCOMPLETE_SUBJECTS = {"6xx3gg2", "a21b9t8"}
GROUP_PREFIXES = {
    "control": "control",
    "plain": "plainv2",
    "pt": "ptv1",
}
GROUP_ORDER = ["control", "plain", "pt"]
PHASE_ORDER = ["baseline", "testing"]


def load_group_data(prefix: str) -> pd.DataFrame:
    files = sorted(DATA_DIR.glob(f"{prefix}_*.json"))
    if not files:
        raise FileNotFoundError(f"No files found for prefix {prefix!r}")
    return pd.concat([pd.read_json(path) for path in files], ignore_index=True)


def build_trial_df() -> pd.DataFrame:
    frames = []
    cols = [
        "subject",
        "trial_type",
        "trial_index",
        "choice",
        "true_label",
        "message_type",
        "message_id",
    ]

    for group, prefix in GROUP_PREFIXES.items():
        df = load_group_data(prefix)
        df = df[~df["subject"].isin(INCOMPLETE_SUBJECTS)].copy()
        df["true_label"] = df["message_type"].combine_first(df["true_label"])
        df = df[df["trial_type"].eq("html-slider-response")][cols].drop_duplicates()
        df.loc[df["trial_index"].between(4, 11), "phase"] = "baseline"
        df.loc[df["trial_index"].between(24, 31), "phase"] = "testing"
        df = df[df["phase"].notna()].copy()
        df["group"] = group
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out["predicted"] = (out["choice"] == "Report Scam").astype(int)
    out["true_label"] = out["true_label"].astype(int)
    out["correct"] = (out["predicted"] == out["true_label"]).astype(int)
    out["group"] = pd.Categorical(out["group"], categories=GROUP_ORDER, ordered=True)
    out["phase"] = pd.Categorical(out["phase"], categories=PHASE_ORDER, ordered=True)
    out["subject"] = out["subject"].astype(str)
    out["message_id"] = out["message_id"].astype(str)
    return out[
        [
            "subject",
            "group",
            "phase",
            "trial_index",
            "message_id",
            "true_label",
            "predicted",
            "correct",
        ]
    ].copy()


def normal_p_values(estimate: float, se: float) -> dict[str, float]:
    z_value = estimate / se
    return {
        "z": float(z_value),
        "p_two_sided": float(2 * stats.norm.sf(abs(z_value))),
        "p_one_sided_pt_better": float(stats.norm.sf(z_value)),
        "ci_low": float(estimate - 1.96 * se),
        "ci_high": float(estimate + 1.96 * se),
    }


def contrast_result(params, cov, names: list[str], weights: dict[str, float]) -> dict:
    contrast = np.zeros(len(names))
    for name, weight in weights.items():
        contrast[names.index(name)] = weight
    param_array = np.asarray(params, dtype=float)
    cov_array = np.asarray(cov, dtype=float)
    estimate = float(contrast @ param_array)
    se = float(np.sqrt(contrast @ cov_array @ contrast))
    return {"estimate_log_odds": estimate, "se": se, **normal_p_values(estimate, se)}


def find_interaction_name(names: list[str], group: str) -> str:
    candidates = [
        name
        for name in names
        if ":" in name and "T.testing" in name and f"T.{group}" in name
    ]
    if len(candidates) != 1:
        raise KeyError(f"Could not identify testing:{group} interaction in {names}")
    return candidates[0]


def fit_gee(df: pd.DataFrame) -> dict:
    formula = (
        "correct ~ C(phase, Treatment(reference='baseline')) "
        "* C(group, Treatment(reference='control'))"
    )
    model = smf.gee(
        formula=formula,
        groups="subject",
        data=df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    result = model.fit()
    names = list(result.params.index)
    interaction_plain = find_interaction_name(names, "plain")
    interaction_pt = find_interaction_name(names, "pt")
    cov = result.cov_params()

    return {
        "model": "GEE logistic DiD, exchangeable participant correlation",
        "formula": formula,
        "n_trials": int(result.nobs),
        "scale": "log_odds",
        "working_correlation": float(result.cov_struct.dep_params),
        "pt_vs_control": contrast_result(
            result.params, cov, names, {interaction_pt: 1.0}
        ),
        "pt_vs_plain": contrast_result(
            result.params,
            cov,
            names,
            {interaction_pt: 1.0, interaction_plain: -1.0},
        ),
        "interaction_terms": {
            "plain_vs_control": {
                "name": interaction_plain,
                "estimate_log_odds": float(result.params[interaction_plain]),
                "se": float(result.bse[interaction_plain]),
                **normal_p_values(
                    float(result.params[interaction_plain]),
                    float(result.bse[interaction_plain]),
                ),
            },
            "pt_vs_control": {
                "name": interaction_pt,
                "estimate_log_odds": float(result.params[interaction_pt]),
                "se": float(result.bse[interaction_pt]),
                **normal_p_values(
                    float(result.params[interaction_pt]),
                    float(result.bse[interaction_pt]),
                ),
            },
        },
    }


def fit_bayesian_glmm(df: pd.DataFrame) -> dict:
    formula = (
        "correct ~ C(phase, Treatment(reference='baseline')) "
        "* C(group, Treatment(reference='control'))"
    )
    vc_formulas = {
        "participant": "0 + C(subject)",
        "message": "0 + C(message_id)",
    }
    model = BinomialBayesMixedGLM.from_formula(formula, vc_formulas, df)
    result = model.fit_vb()
    names = list(model.exog_names)
    interaction_plain = find_interaction_name(names, "plain")
    interaction_pt = find_interaction_name(names, "pt")
    idx_plain = names.index(interaction_plain)
    idx_pt = names.index(interaction_pt)

    fe_mean = np.asarray(result.fe_mean, dtype=float)
    fe_sd = np.asarray(result.fe_sd, dtype=float)

    # statsmodels' VB result exposes marginal posterior SDs, not a full fixed
    # effect covariance matrix, so contrast SEs use the diagonal approximation.
    pt_vs_control_est = float(fe_mean[idx_pt])
    pt_vs_control_se = float(fe_sd[idx_pt])
    pt_vs_plain_est = float(fe_mean[idx_pt] - fe_mean[idx_plain])
    pt_vs_plain_se = float(np.sqrt(fe_sd[idx_pt] ** 2 + fe_sd[idx_plain] ** 2))

    return {
        "model": "Bayesian logistic GLMM via statsmodels variational Bayes",
        "formula": formula,
        "random_intercepts": ["participant", "message"],
        "scale": "log_odds",
        "note": (
            "Approximate normal tests use VB posterior means and marginal SDs; "
            "the PT-vs-Plain contrast uses a diagonal posterior covariance approximation."
        ),
        "pt_vs_control": {
            "estimate_log_odds": pt_vs_control_est,
            "se": pt_vs_control_se,
            **normal_p_values(pt_vs_control_est, pt_vs_control_se),
        },
        "pt_vs_plain": {
            "estimate_log_odds": pt_vs_plain_est,
            "se": pt_vs_plain_se,
            **normal_p_values(pt_vs_plain_est, pt_vs_plain_se),
        },
        "fixed_effects": {
            name: {
                "estimate_log_odds": float(fe_mean[i]),
                "se": float(fe_sd[i]),
                **normal_p_values(float(fe_mean[i]), float(fe_sd[i])),
            }
            for i, name in enumerate(names)
        },
        "variance_components_log_sd": {
            name: {
                "posterior_mean": float(result.vcp_mean[i]),
                "posterior_sd": float(result.vcp_sd[i]),
            }
            for i, name in enumerate(model.vcp_names)
        },
    }


def summarize_cells(df: pd.DataFrame) -> dict:
    cell = (
        df.groupby(["group", "phase"], observed=True)["correct"]
        .agg(["mean", "count"])
        .reset_index()
    )
    cell_summary = {}
    for _, row in cell.iterrows():
        cell_summary[f"{row['group']}_{row['phase']}"] = {
            "accuracy": float(row["mean"]),
            "n_trials": int(row["count"]),
        }

    participant = (
        df.groupby(["subject", "group", "phase"], observed=True)["correct"]
        .mean()
        .reset_index()
    )
    participant_summary = {}
    for group in GROUP_ORDER:
        sub = participant[participant["group"].eq(group)]
        wide = sub.pivot(index="subject", columns="phase", values="correct")
        participant_summary[group] = {
            "n_subjects": int(len(wide)),
            "baseline_mean": float(wide["baseline"].mean()),
            "testing_mean": float(wide["testing"].mean()),
            "gain_mean": float((wide["testing"] - wide["baseline"]).mean()),
        }
    return {
        "cell_trial_accuracy": cell_summary,
        "participant_mean_accuracy": participant_summary,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_trial_df()

    results = {
        "design": (
            "Trial-level binary difference-in-differences test. The key "
            "estimands are phase(testing) x condition interactions."
        ),
        "n_subjects": int(df["subject"].nunique()),
        "n_messages": int(df["message_id"].nunique()),
        "n_trials": int(len(df)),
        "summary": summarize_cells(df),
        "gee_logistic": fit_gee(df),
        "bayesian_glmm": fit_bayesian_glmm(df),
    }

    csv_path = OUTPUT_DIR / "trial_level_correctness.csv"
    json_path = OUTPUT_DIR / "did_trial_level_pt_results.json"
    df.to_csv(csv_path, index=False)
    with json_path.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved trial-level data to {csv_path}")
    print(f"Saved results to {json_path}")
    print(f"n_subjects={results['n_subjects']}, n_messages={results['n_messages']}, "
          f"n_trials={results['n_trials']}")
    for group, vals in results["summary"]["participant_mean_accuracy"].items():
        print(
            f"{group:7s}: baseline={vals['baseline_mean']:.3f}, "
            f"testing={vals['testing_mean']:.3f}, gain={vals['gain_mean']:+.3f}, "
            f"n={vals['n_subjects']}"
        )

    for model_name in ["gee_logistic", "bayesian_glmm"]:
        model_result = results[model_name]
        print("\n" + model_result["model"])
        for contrast in ["pt_vs_control", "pt_vs_plain"]:
            res = model_result[contrast]
            odds_ratio = float(np.exp(res["estimate_log_odds"]))
            print(
                f"{contrast}: logOR={res['estimate_log_odds']:+.3f}, "
                f"OR={odds_ratio:.3f}, 95% CI logOR="
                f"[{res['ci_low']:+.3f}, {res['ci_high']:+.3f}], "
                f"z={res['z']:+.3f}, p2={res['p_two_sided']:.4f}, "
                f"p1_PT_better={res['p_one_sided_pt_better']:.4f}"
            )


if __name__ == "__main__":
    main()
