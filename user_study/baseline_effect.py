from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from user_study.user_study_results import INCOMPLETE_SUBJECTS, load_group_data


BASELINE_VALUES = [value / 8 for value in range(8)]
CONDITIONS = ["control", "plain", "pt"]


def accuracy_to_fraction_str(value: float, denominator: int = 8) -> str:
    numerator = int(round(value * denominator))
    return f"{numerator}/{denominator}"


def prepare_accuracy_dataframe() -> pd.DataFrame:
    group_sources = {
        "control": load_group_data("control"),
        "plain": load_group_data("plainv2"),
        "pt": load_group_data("ptv1"),
    }

    subject_frames: list[pd.DataFrame] = []
    cols = [
        "subject",
        "trial_type",
        "trial_index",
        "choice",
        "true_label",
        "message_type",
    ]

    for condition, df in group_sources.items():
        df = df[~df["subject"].isin(INCOMPLETE_SUBJECTS)].copy()
        df["true_label"] = df["message_type"].combine_first(df["true_label"])
        df = df[df["trial_type"].eq("html-slider-response")][cols].drop_duplicates().copy()

        df.loc[df["trial_index"].between(4, 11), "phase"] = "baseline"
        df.loc[df["trial_index"].between(24, 31), "phase"] = "testing"
        df = df[df["phase"].notna()].copy()

        df["predicted"] = (df["choice"] == "Report Scam").astype(int)
        df["true_label"] = df["true_label"].astype(int)
        df["is_correct"] = (df["predicted"] == df["true_label"]).astype(float)

        subject_accuracy = (
            df.groupby(["subject", "phase"])["is_correct"]
            .mean()
            .unstack("phase")
            .rename(
                columns={
                    "baseline": "pre_test_accuracy",
                    "testing": "post_test_accuracy",
                }
            )
            .reset_index()
        )
        subject_accuracy["condition"] = condition
        subject_frames.append(subject_accuracy)

    accuracy_df = pd.concat(subject_frames, ignore_index=True)
    accuracy_df["condition"] = pd.Categorical(
        accuracy_df["condition"], categories=CONDITIONS, ordered=True
    )

    missing_phase = accuracy_df[
        accuracy_df[["pre_test_accuracy", "post_test_accuracy"]].isna().any(axis=1)
    ]
    if not missing_phase.empty:
        raise ValueError(
            "Some subjects are missing baseline or post-test accuracy values: "
            f"{missing_phase['subject'].tolist()}"
        )

    print(f"Prepared subject-level dataset with {len(accuracy_df)} participants.")
    print(
        accuracy_df.groupby("condition", observed=False)["subject"].nunique().to_string()
    )
    return accuracy_df


def design_row(model, pre_test_accuracy: float, condition: str) -> np.ndarray:
    new_data = pd.DataFrame(
        {
            "pre_test_accuracy": [pre_test_accuracy],
            "condition": pd.Categorical([condition], categories=CONDITIONS, ordered=True),
        }
    )
    design = build_design_matrices([model.model.data.design_info], new_data)[0]
    return np.asarray(design)[0]


def contrast_stats(
    model, left_condition: str, right_condition: str, baseline_value: float
) -> dict[str, float]:
    left = design_row(model, baseline_value, left_condition)
    right = design_row(model, baseline_value, right_condition)
    contrast = left - right

    params = model.params.to_numpy()
    cov = model.cov_params().to_numpy()
    estimate = float(contrast @ params)
    se = float(np.sqrt(contrast @ cov @ contrast))
    t_stat = estimate / se
    p_value = 2 * stats.t.sf(np.abs(t_stat), df=model.df_resid)
    t_crit = stats.t.ppf(0.975, df=model.df_resid)
    ci_low = estimate - t_crit * se
    ci_high = estimate + t_crit * se

    return {
        "estimate": estimate,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def main() -> None:
    accuracy_df = prepare_accuracy_dataframe()

    model = smf.ols(
        "post_test_accuracy ~ pre_test_accuracy * C(condition)",
        data=accuracy_df,
    ).fit()

    print("\n" + "=" * 100)
    print("Interaction model summary")
    print("=" * 100)
    print(model.summary())

    interaction_test = model.f_test(
        [
            "pre_test_accuracy:C(condition)[T.plain] = 0",
            "pre_test_accuracy:C(condition)[T.pt] = 0",
        ]
    )
    interaction_f = float(interaction_test.fvalue)
    interaction_p = float(interaction_test.pvalue)

    print("\n" + "=" * 100)
    print("Omnibus interaction test")
    print("=" * 100)
    print(
        f"F({int(interaction_test.df_num)}, {int(interaction_test.df_denom)}) = "
        f"{interaction_f:.4f}, p = {interaction_p:.6f}"
    )
    if interaction_p < 0.05:
        print("Treatment effect depends on baseline accuracy.")
    else:
        print("No evidence that treatment effect depends on baseline accuracy.")

    params = model.params
    control_slope = params["pre_test_accuracy"]
    plain_slope = params["pre_test_accuracy"] + params[
        "pre_test_accuracy:C(condition)[T.plain]"
    ]
    pt_slope = params["pre_test_accuracy"] + params[
        "pre_test_accuracy:C(condition)[T.pt]"
    ]

    print("\n" + "=" * 100)
    print("Estimated pre-test slopes by condition")
    print("=" * 100)
    print(f"control: {control_slope:.4f}")
    print(f"plain:   {plain_slope:.4f}")
    print(f"pt:      {pt_slope:.4f}")

    print("\n" + "=" * 100)
    print("Adjusted pairwise comparisons at baseline values 0/8 through 7/8")
    print("=" * 100)
    for baseline_value in BASELINE_VALUES:
        filtered_df = accuracy_df[accuracy_df["pre_test_accuracy"] == baseline_value]
        filtered_counts = (
            filtered_df.groupby("condition", observed=False)["subject"]
            .nunique()
            .reindex(CONDITIONS, fill_value=0)
        )
        predictions = {
            condition: float(design_row(model, baseline_value, condition) @ params.to_numpy())
            for condition in CONDITIONS
        }

        print(
            f"\nBaseline pre-test accuracy = {accuracy_to_fraction_str(baseline_value)} "
            f"({baseline_value:.3f})"
        )
        print(
            "User count at this baseline: "
            + ", ".join(
                f"{condition}={int(filtered_counts[condition])}"
                for condition in CONDITIONS
            )
        )
        print("Predicted post-test accuracy:")
        for condition in CONDITIONS:
            print(f"  {condition}: {predictions[condition]:.4f}")

        for left, right in [("pt", "plain"), ("pt", "control"), ("plain", "control")]:
            result = contrast_stats(model, left, right, baseline_value)
            print(
                f"{left.upper()} vs {right.upper()}: "
                f"diff={result['estimate']:.4f}, "
                f"SE={result['se']:.4f}, "
                f"t={result['t_stat']:.4f}, "
                f"p={result['p_value']:.6f}, "
                f"95% CI=[{result['ci_low']:.4f}, {result['ci_high']:.4f}]"
            )


if __name__ == "__main__":
    main()
