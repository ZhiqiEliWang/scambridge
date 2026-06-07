"""Modeling pre-train vs post-train accuracy.

Four sections:
  Section 1 - One-way ANOVA on accuracy gain (testing - baseline) across all
              three conditions, followed by pairwise two-sample (Welch)
              t-tests between each pair of groups on the gain, plus a
              post-hoc power analysis.
  Section 2 - Pairwise one-way ANOVAs on post-training accuracy for
              (plain vs pt) and (control vs pt). No baseline covariate,
              matching the standard one-way ANOVA specification
              (df_num = 1, df_den = n - 2).
  Section 3 - OLS interaction model:
                  post_test_accuracy ~ pre_test_accuracy * C(condition)
              Tests whether the treatment effect depends on baseline
              accuracy (condition x baseline interaction).
  Section 4 - Mixed ANOVA (2 x 3): time (pre/post) x condition
              (control/plain/pt). Textbook design for a pre/post
              between-groups study. The time x condition interaction
              directly tests "do groups improve differently." Reports
              the F for each main effect and the interaction, plus the
              within-subject simple effects (paired t-test pre vs post)
              per condition.
"""

import os
import json
import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.formula.api as smf
from copy import deepcopy
from itertools import combinations
from scipy.stats import f_oneway, ttest_ind, ttest_rel
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.power import FTestAnovaPower


TRIAL_COLS = ['subject', 'rt', 'trial_type', 'trial_index',
              'choice', 'confidence', 'correct', 'message_id', 'true_label']


def _per_subject_accuracy(raw_df):
    """Build per-subject baseline and testing accuracy for one group df."""
    df = deepcopy(raw_df)
    df['true_label'] = df['message_type'].combine_first(df['true_label'])
    df = df[df.trial_type.isin(['html-slider-response'])][TRIAL_COLS].copy()
    df = df.drop_duplicates()
    df.loc[df['trial_index'].between(4, 11), 'phase'] = 'baseline'
    df.loc[df['trial_index'].between(24, 31), 'phase'] = 'testing'
    df['predicted'] = (df['choice'] == 'Report Scam').astype(int)
    df['true_label'] = df['true_label'].astype(int)
    df = df.dropna(subset=['phase'])

    df['is_correct'] = (df['true_label'] == df['predicted']).astype(int)
    acc = (df.groupby(['subject', 'phase'])['is_correct']
             .mean()
             .unstack('phase')
             .reset_index())
    return acc


def build_subject_accuracy_df(control_df, plain_df, pt_df):
    """Return a long-form per-subject dataframe.

    Columns: subject, group, baseline, testing, gain.
    Only subjects with both baseline and testing accuracy are kept.
    """
    frames = []
    for name, raw in [('control', control_df), ('plain', plain_df), ('pt', pt_df)]:
        acc = _per_subject_accuracy(raw)
        acc['group'] = name
        frames.append(acc)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=['baseline', 'testing']).copy()
    out['gain'] = out['testing'] - out['baseline']
    return out[['subject', 'group', 'baseline', 'testing', 'gain']]


def section_anova_gain(subject_df, group_names=('control', 'plain', 'pt')):
    """Section 1: one-way ANOVA on gain scores with post-hoc power analysis."""
    print(f"\n{'#' * 70}")
    print("Section 1: One-way ANOVA on accuracy gain (testing - baseline)")
    print(f"{'#' * 70}")

    gain_samples = [subject_df.loc[subject_df['group'] == g, 'gain'].values
                    for g in group_names]
    f_stat, anova_p = f_oneway(*gain_samples)

    grand_mean = np.mean(np.concatenate(gain_samples))
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in gain_samples)
    ss_within = sum(((g - np.mean(g)) ** 2).sum() for g in gain_samples)
    ss_total = ss_between + ss_within
    eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
    n_total = sum(len(g) for g in gain_samples)
    k_groups = len(gain_samples)
    df_between = k_groups - 1
    df_within = n_total - k_groups

    results = {
        'F': float(f_stat),
        'df_between': int(df_between),
        'df_within': int(df_within),
        'p': float(anova_p),
        'eta_squared': float(eta_sq),
        'n': int(n_total),
        'group_gains': {
            g: {
                'mean': float(np.mean(subject_df.loc[subject_df['group'] == g, 'gain'])),
                'std': float(np.std(subject_df.loc[subject_df['group'] == g, 'gain'], ddof=1)),
                'n': int((subject_df['group'] == g).sum()),
            }
            for g in group_names
        },
    }

    for g in group_names:
        info = results['group_gains'][g]
        print(f"  {g.upper():7}: gain = {info['mean']:+.3f} +/- {info['std']:.3f} (n = {info['n']})")
    sig = "*" if anova_p < 0.05 else ""
    print(f"F({df_between}, {df_within}) = {f_stat:.3f}, p = {anova_p:.4f}{sig}, "
          f"eta^2 = {eta_sq:.3f}")

    # Post-hoc power analysis.
    # Cohen's f is the standardized effect size for the omnibus F-test:
    #   f = sqrt(eta^2 / (1 - eta^2))
    # Conventions: f = 0.10 (small), 0.25 (medium), 0.40 (large).
    cohens_f = float(np.sqrt(eta_sq / (1 - eta_sq))) if eta_sq < 1 else np.inf
    alpha = 0.05
    power_analysis = FTestAnovaPower()

    observed_power = float(power_analysis.power(
        effect_size=cohens_f, nobs=n_total, alpha=alpha, k_groups=k_groups))

    required_n = {}
    for target_power in [0.80, 0.90, 0.95]:
        total_n = float(power_analysis.solve_power(
            effect_size=cohens_f, alpha=alpha, power=target_power,
            k_groups=k_groups))
        required_n[f'power_{int(target_power * 100)}'] = {
            'total_n': total_n,
            'per_group_n': total_n / k_groups,
        }

    reference_effects = {}
    for label, f_ref in [('small', 0.10), ('medium', 0.25), ('large', 0.40)]:
        total_n = float(power_analysis.solve_power(
            effect_size=f_ref, alpha=alpha, power=0.80, k_groups=k_groups))
        reference_effects[label] = {
            'cohens_f': f_ref,
            'total_n_power80': total_n,
            'per_group_n_power80': total_n / k_groups,
        }

    results['power_analysis'] = {
        'cohens_f': cohens_f,
        'alpha': alpha,
        'k_groups': int(k_groups),
        'observed_total_n': int(n_total),
        'observed_power': observed_power,
        'required_n_for_observed_effect': required_n,
        'reference_effects_power80': reference_effects,
    }

    # Pairwise two-sample (Welch) t-tests on the accuracy gain.
    # Welch's t-test does not assume equal variances; more robust than
    # Student's t when group variances/sizes differ. Raw (uncorrected)
    # p-values are reported.
    pairwise_gain = {}
    n_pairs = k_groups * (k_groups - 1) // 2
    print("\n-- Pairwise two-sample t-tests on accuracy gain (Welch) --")
    for g1, g2 in combinations(group_names, 2):
        x1 = subject_df.loc[subject_df['group'] == g1, 'gain'].values
        x2 = subject_df.loc[subject_df['group'] == g2, 'gain'].values
        t_stat, p_val = ttest_ind(x2, x1, equal_var=False)
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
        # Welch-Satterthwaite degrees of freedom.
        num = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2
        den = ((s1 ** 2 / n1) ** 2 / (n1 - 1)
               + (s2 ** 2 / n2) ** 2 / (n2 - 1))
        welch_df = num / den if den > 0 else np.nan
        pooled_sd = float(np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2)
                                  / (n1 + n2 - 2))) if (n1 + n2 - 2) > 0 else np.nan
        cohens_d = (m2 - m1) / pooled_sd if pooled_sd and pooled_sd > 0 else np.nan
        pair_key = f'{g2}_vs_{g1}'
        pairwise_gain[pair_key] = {
            'group_a': g1,
            'group_b': g2,
            'mean_a': m1,
            'mean_b': m2,
            'n_a': int(n1),
            'n_b': int(n2),
            'diff_b_minus_a': float(m2 - m1),
            't': float(t_stat),
            'df': float(welch_df),
            'p': float(p_val),
            'cohens_d': float(cohens_d),
        }
        sig = "*" if p_val < alpha else ""
        print(f"  {g2.upper():7} - {g1.upper():7}: "
              f"diff = {m2 - m1:+.3f}, t({welch_df:.1f}) = {t_stat:+.3f}, "
              f"p = {p_val:.4f}{sig}, d = {cohens_d:+.3f}")

    results['pairwise_gain_ttests'] = {
        'method': 'welch_two_sample',
        'alpha': alpha,
        'n_comparisons': int(n_pairs),
        'comparisons': pairwise_gain,
    }

    print(f"\n-- Post-hoc power analysis --")
    print(f"Observed effect size: Cohen's f = {cohens_f:.3f} "
          f"(eta^2 = {eta_sq:.3f}; small=0.10, medium=0.25, large=0.40)")
    print(f"Observed power at current N (total = {n_total}, "
          f"alpha = {alpha}): {observed_power:.3f}")
    print("Sample size needed to detect the observed effect size:")
    for key, info in required_n.items():
        pct = key.split('_')[1]
        print(f"  power = 0.{pct}: total N = {info['total_n']:.0f}, "
              f"per group = {info['per_group_n']:.0f}")
    print("Reference (per-group N for 80% power, alpha = 0.05):")
    for label, info in reference_effects.items():
        print(f"  {label:6} effect (f = {info['cohens_f']:.2f}): "
              f"per group = {info['per_group_n_power80']:.0f}")

    return results


def _anova_post_pair(subject_df, group_a, group_b):
    """Run a one-way ANOVA on post-training accuracy for a pair of groups.

    No covariate. Reports the F-test with df_num = 1 and df_den = n - 2,
    the group means/SDs, and Cohen's d using the pooled SD.
    """
    x1 = subject_df.loc[subject_df['group'] == group_a, 'testing'].values
    x2 = subject_df.loc[subject_df['group'] == group_b, 'testing'].values
    f_stat, p_val = f_oneway(x1, x2)
    n1, n2 = len(x1), len(x2)
    m1, m2 = float(np.mean(x1)), float(np.mean(x2))
    s1, s2 = float(np.std(x1, ddof=1)), float(np.std(x2, ddof=1))
    pooled_sd = float(np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2)
                              / (n1 + n2 - 2))) if (n1 + n2 - 2) > 0 else np.nan
    cohens_d = (m2 - m1) / pooled_sd if pooled_sd and pooled_sd > 0 else np.nan
    df_num = 1
    df_den = n1 + n2 - 2
    ss_between = (n1 * (m1 - np.mean(np.concatenate([x1, x2]))) ** 2
                  + n2 * (m2 - np.mean(np.concatenate([x1, x2]))) ** 2)
    ss_within = ((x1 - m1) ** 2).sum() + ((x2 - m2) ** 2).sum()
    eta_sq = float(ss_between / (ss_between + ss_within)) if (ss_between + ss_within) > 0 else np.nan
    return {
        'group_a': group_a,
        'group_b': group_b,
        'mean_a': m1,
        'mean_b': m2,
        'std_a': s1,
        'std_b': s2,
        'n_a': int(n1),
        'n_b': int(n2),
        'diff_b_minus_a': float(m2 - m1),
        'F': float(f_stat),
        'df_num': int(df_num),
        'df_den': int(df_den),
        'p': float(p_val),
        'eta_squared': eta_sq,
        'cohens_d': float(cohens_d),
    }


def section_anova_post_training(subject_df):
    """Section 2: pairwise one-way ANOVAs on post-training accuracy."""
    print(f"\n{'#' * 70}")
    print("Section 2: One-way ANOVAs on post-training accuracy")
    print(f"{'#' * 70}")

    pairs = [('plain', 'pt'), ('control', 'pt')]
    pairwise = {}
    alpha = 0.05
    for group_a, group_b in pairs:
        res = _anova_post_pair(subject_df, group_a, group_b)
        pairwise[f'{group_b}_vs_{group_a}'] = res
        print(f"\n-- {group_b.upper()} vs {group_a.upper()} --")
        print(f"  {group_a.upper():7}: post = {res['mean_a']:.3f} +/- "
              f"{res['std_a']:.3f} (n = {res['n_a']})")
        print(f"  {group_b.upper():7}: post = {res['mean_b']:.3f} +/- "
              f"{res['std_b']:.3f} (n = {res['n_b']})")
        sig = "*" if res['p'] < alpha else ""
        print(f"  F({res['df_num']}, {res['df_den']}) = {res['F']:.3f}, "
              f"p = {res['p']:.4f}{sig}, eta^2 = {res['eta_squared']:.3f}, "
              f"d = {res['cohens_d']:+.3f}")

    return {'pairwise_anovas': pairwise}


def section_interaction_model(subject_df, reference_condition='control'):
    """Section 3: OLS interaction model post ~ pre * C(condition).

    Fits an OLS regression of post-training accuracy on baseline accuracy,
    condition (categorical), and their interaction. The interaction term
    asks whether the treatment effect depends on baseline accuracy.
    Also reports a Type II ANOVA decomposition so the overall contribution
    of each term (including the interaction) can be read off directly.
    """
    print(f"\n{'#' * 70}")
    print("Section 3: OLS interaction model "
          "(post ~ pre * C(condition))")
    print(f"{'#' * 70}")

    model_df = subject_df.rename(columns={
        'baseline': 'pre_test_accuracy',
        'testing': 'post_test_accuracy',
        'group': 'condition',
    })[['subject', 'condition', 'pre_test_accuracy', 'post_test_accuracy']].copy()

    formula = (f"post_test_accuracy ~ pre_test_accuracy * "
               f"C(condition, Treatment(reference='{reference_condition}'))")
    model = smf.ols(formula, data=model_df).fit()
    anova_table = anova_lm(model, typ=2)

    print(f"\nReference condition: {reference_condition}")
    print(f"n = {int(model.nobs)}, R^2 = {model.rsquared:.3f}, "
          f"adj R^2 = {model.rsquared_adj:.3f}")
    print(f"F({int(model.df_model)}, {int(model.df_resid)}) = "
          f"{model.fvalue:.3f}, p = {model.f_pvalue:.4g}")

    print("\n-- Coefficients --")
    alpha = 0.05
    coefs = {}
    conf_int = model.conf_int(alpha=alpha)
    for name in model.params.index:
        beta = float(model.params[name])
        se = float(model.bse[name])
        t = float(model.tvalues[name])
        p = float(model.pvalues[name])
        ci_low = float(conf_int.loc[name, 0])
        ci_high = float(conf_int.loc[name, 1])
        sig = "*" if p < alpha else ""
        print(f"  {name:70s} beta = {beta:+.3f}, SE = {se:.3f}, "
              f"t = {t:+.3f}, p = {p:.4g}{sig}, "
              f"95% CI = [{ci_low:+.3f}, {ci_high:+.3f}]")
        coefs[name] = {
            'beta': beta,
            'se': se,
            't': t,
            'p': p,
            'ci_low': ci_low,
            'ci_high': ci_high,
        }

    print("\n-- Type II ANOVA table --")
    # eta^2 = SS_effect / SS_total (total = sum of all SS including residual).
    # partial eta^2 = SS_effect / (SS_effect + SS_residual).
    ss_total = float(anova_table['sum_sq'].sum())
    ss_resid = float(anova_table.loc['Residual', 'sum_sq']) \
        if 'Residual' in anova_table.index else np.nan
    anova_records = {}
    for term in anova_table.index:
        row = anova_table.loc[term]
        sum_sq = float(row['sum_sq'])
        df = float(row['df'])
        f_val = float(row['F']) if not pd.isna(row['F']) else np.nan
        p_val = float(row['PR(>F)']) if not pd.isna(row['PR(>F)']) else np.nan
        eta_sq = sum_sq / ss_total if ss_total > 0 else np.nan
        if term == 'Residual' or np.isnan(f_val):
            partial_eta_sq = np.nan
        else:
            denom = sum_sq + ss_resid
            partial_eta_sq = sum_sq / denom if denom > 0 else np.nan
        sig = "*" if (not np.isnan(p_val) and p_val < alpha) else ""
        eta_str = f"{eta_sq:.3f}" if not np.isnan(eta_sq) else "   NA"
        peta_str = f"{partial_eta_sq:.3f}" if not np.isnan(partial_eta_sq) else "   NA"
        print(f"  {term:60s} SS = {sum_sq:.3f}, df = {df:.0f}, "
              f"F = {f_val:.3f}, p = {p_val:.4g}{sig}, "
              f"eta^2 = {eta_str}, partial eta^2 = {peta_str}")
        anova_records[term] = {
            'sum_sq': sum_sq,
            'df': df,
            'F': f_val,
            'p': p_val,
            'eta_squared': float(eta_sq) if not np.isnan(eta_sq) else None,
            'partial_eta_squared': (float(partial_eta_sq)
                                    if not np.isnan(partial_eta_sq) else None),
        }

    results = {
        'formula': formula,
        'reference_condition': reference_condition,
        'n': int(model.nobs),
        'r_squared': float(model.rsquared),
        'adj_r_squared': float(model.rsquared_adj),
        'f_stat': float(model.fvalue),
        'f_pvalue': float(model.f_pvalue),
        'df_model': int(model.df_model),
        'df_resid': int(model.df_resid),
        'coefficients': coefs,
        'anova_type2': anova_records,
    }
    return results


def section_mixed_anova(subject_df, group_names=('control', 'plain', 'pt')):
    """Section 4: Mixed ANOVA (2 x 3) time x condition.

    Between-subjects factor: condition (control/plain/pt).
    Within-subjects factor:  time (pre = baseline, post = testing).

    The time x condition interaction is the direct test of "do groups
    improve differently," i.e. the primary hypothesis of a pre/post
    between-groups design. Within-subject simple effects (paired t-test
    of pre vs post) are reported per condition.
    """
    print(f"\n{'#' * 70}")
    print("Section 4: Mixed ANOVA (2 x 3) -- time (pre/post) x condition")
    print(f"{'#' * 70}")

    long_df = subject_df.melt(
        id_vars=['subject', 'group'],
        value_vars=['baseline', 'testing'],
        var_name='time',
        value_name='accuracy',
    )
    long_df['time'] = long_df['time'].map({'baseline': 'pre', 'testing': 'post'})
    long_df = long_df.rename(columns={'group': 'condition'})
    long_df['condition'] = pd.Categorical(
        long_df['condition'], categories=list(group_names), ordered=False)
    long_df['time'] = pd.Categorical(
        long_df['time'], categories=['pre', 'post'], ordered=False)

    aov = pg.mixed_anova(
        data=long_df, dv='accuracy', within='time',
        between='condition', subject='subject')

    alpha = 0.05
    print("\n-- Mixed ANOVA table --")
    anova_records = {}
    for _, row in aov.iterrows():
        source = str(row['Source'])
        f_val = float(row['F']) if not pd.isna(row['F']) else np.nan
        p_col = 'p-unc' if 'p-unc' in row.index else 'p_unc'
        p_val = (float(row[p_col])
                 if p_col in row.index and not pd.isna(row[p_col])
                 else np.nan)
        df1 = float(row['DF1']) if not pd.isna(row['DF1']) else np.nan
        df2 = float(row['DF2']) if not pd.isna(row['DF2']) else np.nan
        np2 = (float(row['np2'])
               if 'np2' in row.index and not pd.isna(row['np2']) else np.nan)
        sig = "*" if (not np.isnan(p_val) and p_val < alpha) else ""
        p_str = f"{p_val:.4g}" if not np.isnan(p_val) else "NA"
        np2_str = f"{np2:.3f}" if not np.isnan(np2) else "  NA"
        f_str = f"{f_val:.3f}" if not np.isnan(f_val) else "   NA"
        print(f"  {source:25s} F({df1:.0f}, {df2:.0f}) = {f_str}, "
              f"p = {p_str}{sig}, partial eta^2 = {np2_str}")
        anova_records[source] = {
            'F': f_val if not np.isnan(f_val) else None,
            'df1': df1 if not np.isnan(df1) else None,
            'df2': df2 if not np.isnan(df2) else None,
            'p': p_val if not np.isnan(p_val) else None,
            'partial_eta_squared': np2 if not np.isnan(np2) else None,
        }

    # Within-subject simple effects: paired t-test (pre vs post) per
    # condition. Answers "does this condition show a reliable pre->post
    # change, holding condition fixed?"
    print("\n-- Within-subject simple effects (paired t-test pre vs post) --")
    simple_effects = {}
    for g in group_names:
        sub = subject_df.loc[subject_df['group'] == g]
        pre = sub['baseline'].values
        post = sub['testing'].values
        n = len(sub)
        diff = post - pre
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if n > 1 else np.nan
        t_stat, p_val = ttest_rel(post, pre)
        # Cohen's d_z for paired samples: mean(diff) / sd(diff).
        cohens_dz = mean_diff / sd_diff if sd_diff and sd_diff > 0 else np.nan
        sig = "*" if p_val < alpha else ""
        print(f"  {g.upper():7}: pre = {np.mean(pre):.3f}, post = "
              f"{np.mean(post):.3f}, diff = {mean_diff:+.3f}, "
              f"t({n - 1}) = {t_stat:+.3f}, p = {p_val:.4f}{sig}, "
              f"dz = {cohens_dz:+.3f}")
        simple_effects[g] = {
            'n': int(n),
            'mean_pre': float(np.mean(pre)),
            'mean_post': float(np.mean(post)),
            'mean_diff': mean_diff,
            'sd_diff': sd_diff if not np.isnan(sd_diff) else None,
            't': float(t_stat),
            'df': int(n - 1),
            'p': float(p_val),
            'cohens_dz': float(cohens_dz) if not np.isnan(cohens_dz) else None,
        }

    return {
        'design': '2x3 mixed ANOVA (time[pre/post] x condition)',
        'anova_table': anova_records,
        'simple_effects_within_condition': simple_effects,
    }


def modeling_pre_train_acc(control_df, plain_df, pt_df, plot_dir):
    """Run Section 1 (ANOVA on gains), Section 2 (ANOVAs on post-test),
    Section 3 (OLS interaction model), and Section 4 (2 x 3 mixed ANOVA)."""
    os.makedirs(plot_dir, exist_ok=True)
    subject_df = build_subject_accuracy_df(control_df, plain_df, pt_df)

    anova_results = section_anova_gain(subject_df)
    post_anova_results = section_anova_post_training(subject_df)
    interaction_results = section_interaction_model(subject_df)
    mixed_anova_results = section_mixed_anova(subject_df)

    results = {
        'anova_accuracy_gain_3groups': anova_results,
        'anova_post_training': post_anova_results,
        'interaction_model': interaction_results,
        'mixed_anova_2x3': mixed_anova_results,
    }
    results_path = os.path.join(plot_dir, 'modeling_pre_train_acc.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to: {results_path}")
    return results


if __name__ == "__main__":
    from user_study.user_study_results import load_group_data, INCOMPLETE_SUBJECTS

    plain_df = load_group_data('plainv2')
    control_df = load_group_data('control')
    pt_df = load_group_data('ptv1')

    plain_df = plain_df[~plain_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    control_df = control_df[~control_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    pt_df = pt_df[~pt_df['subject'].isin(INCOMPLETE_SUBJECTS)]

    modeling_pre_train_acc(
        control_df, plain_df, pt_df,
        "user_study/results/modeling_pre_train_acc/",
    )
