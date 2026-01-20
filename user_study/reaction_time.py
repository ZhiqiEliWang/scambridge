"""
Reaction Time Analysis for User Study
Analyzes RT data to understand cognitive processes in scam detection

Analysis 1: RT changes from baseline to testing (cognitive engagement/learning)
Analysis 2: Speed-accuracy tradeoff
Analysis 5: RT × Confidence interaction
"""

# TODO: Remove unused code that didn't make it into the paper

import pandas as pd
import numpy as np
import os
import json
from scipy.stats import ttest_rel, ttest_ind, pearsonr, spearmanr
from scipy.stats import f_oneway, kruskal
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy

import config.viz_config as viz_config

viz_config.set_paper_style()

PALETTE_COLORS = sns.color_palette("colorblind", n_colors=3)
GROUP_COLORS = {
    'control': PALETTE_COLORS[0],
    'plain': PALETTE_COLORS[1], 
    'pt': PALETTE_COLORS[2]
}
GROUP_COLORS_UPPER = {k.upper(): v for k, v in GROUP_COLORS.items()}
GROUP_LABELS = {'control': 'Control', 'plain': 'Plain', 'pt': 'PT'}

INCOMPLETE_SUBJECTS = ['6xx3gg2', 'a21b9t8']
TOTAL_SUBJECTS = 196


def format_pvalue(p):
    """Format p-value with scientific notation for very small values."""
    if p < 0.0001:
        return f"{p:.2e}"
    else:
        return f"{p:.4f}"


def load_group_data(prefix):
    """Load and combine all JSON files for a given group prefix."""
    directory = 'user_study/user_study_data/'
    json_files = [f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith('.json')]
    if not json_files:
        print(f"No files found for prefix '{prefix}'")
        return None
    print(f"Found {len(json_files)} files for '{prefix}'")
    df_list = [pd.read_json(os.path.join(directory, f)) for f in json_files]
    return pd.concat(df_list, ignore_index=True)


def preprocess_rt_data(control_df, plain_df, pt_df):
    """Preprocess and combine data for RT analysis."""
    cols = ['subject', 'rt', 'trial_type', 'trial_index',
            'choice', 'confidence', 'correct', 'message_id', 'true_label', 'message_type']
    
    group_names = ['control', 'plain', 'pt']
    all_data = []
    
    for group_name, df in zip(group_names, [control_df, plain_df, pt_df]):
        df = df.copy()
        df['true_label'] = df['message_type'].combine_first(df['true_label'])
        df = df[df.trial_type.isin(['html-slider-response'])][cols].copy()
        df = df.drop_duplicates()
        
        # Assign phase
        df.loc[df['trial_index'].between(4, 11), 'phase'] = 'baseline'
        df.loc[df['trial_index'].between(24, 31), 'phase'] = 'testing'
        
        # Convert choice to predicted label
        df['predicted'] = (df['choice'] == 'Report Scam').astype(int)
        df['true_label'] = df['true_label'].astype(int)
        df['correct'] = (df['predicted'] == df['true_label']).astype(int)
        
        # Add group label
        df['group'] = group_name
        
        # Filter to valid phases only
        df = df[df['phase'].notna()]
        
        all_data.append(df)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Convert RT from ms to seconds for readability
    combined_df['rt_sec'] = combined_df['rt'] / 1000
    
    # Remove extreme outliers (RT < 500ms or > 120s)
    n_before = len(combined_df)
    combined_df = combined_df[(combined_df['rt'] >= 500) & (combined_df['rt'] <= 120000)]
    n_after = len(combined_df)
    print(f"Removed {n_before - n_after} outlier trials ({(n_before-n_after)/n_before*100:.1f}%)")
    
    return combined_df


def analysis1_rt_learning(df, plot_dir):
    """
    Analysis 1: RT changes from baseline to testing across conditions
    Tests whether RT changes differently across groups, indicating different learning patterns
    """
    print("\n" + "="*60)
    print("ANALYSIS 1: RT Changes from Baseline to Testing")
    print("="*60)
    
    os.makedirs(plot_dir, exist_ok=True)
    
    # Calculate per-subject mean RT for each phase
    subject_rt = df.groupby(['subject', 'group', 'phase'])['rt_sec'].agg(['mean', 'std', 'count']).reset_index()
    subject_rt.columns = ['subject', 'group', 'phase', 'mean_rt', 'std_rt', 'n_trials']
    
    # Pivot for paired comparisons
    subject_rt_pivot = subject_rt.pivot(index=['subject', 'group'], columns='phase', values='mean_rt').reset_index()
    subject_rt_pivot['rt_change'] = subject_rt_pivot['testing'] - subject_rt_pivot['baseline']
    subject_rt_pivot['rt_change_pct'] = (subject_rt_pivot['rt_change'] / subject_rt_pivot['baseline']) * 100
    
    results = {'by_group': {}}
    
    # Per-group analysis
    for group in ['control', 'plain', 'pt']:
        group_data = subject_rt_pivot[subject_rt_pivot['group'] == group].dropna()
        
        baseline_rt = group_data['baseline']
        testing_rt = group_data['testing']
        rt_change = group_data['rt_change']
        
        t_stat, p_value = ttest_rel(testing_rt, baseline_rt)
        
        results['by_group'][group] = {
            'baseline_mean': baseline_rt.mean(),
            'baseline_std': baseline_rt.std(),
            'testing_mean': testing_rt.mean(),
            'testing_std': testing_rt.std(),
            'change_mean': rt_change.mean(),
            'change_std': rt_change.std(),
            'change_pct': rt_change.mean() / baseline_rt.mean() * 100,
            't_stat': t_stat,
            'p_value': p_value,
            'n': len(group_data)
        }
        
        sig = "*" if p_value < 0.05 else ""
        print(f"\n{group.upper()}:")
        print(f"  Baseline RT: {baseline_rt.mean():.2f}s ± {baseline_rt.std():.2f}s")
        print(f"  Testing RT:  {testing_rt.mean():.2f}s ± {testing_rt.std():.2f}s")
        print(f"  Change:      {rt_change.mean():+.2f}s ({rt_change.mean()/baseline_rt.mean()*100:+.1f}%)")
        print(f"  Paired t-test: t={t_stat:.3f}, p={format_pvalue(p_value)}{sig}")
    
    # Between-group comparison of RT change
    print("\n--- Between-Group Comparison of RT Change ---")
    control_change = subject_rt_pivot[subject_rt_pivot['group'] == 'control']['rt_change'].dropna()
    plain_change = subject_rt_pivot[subject_rt_pivot['group'] == 'plain']['rt_change'].dropna()
    pt_change = subject_rt_pivot[subject_rt_pivot['group'] == 'pt']['rt_change'].dropna()
    
    # One-way ANOVA
    f_stat, anova_p = f_oneway(control_change, plain_change, pt_change)
    results['between_group_anova'] = {'F': f_stat, 'p': anova_p}
    sig = "*" if anova_p < 0.05 else ""
    print(f"  ANOVA on RT change: F={f_stat:.3f}, p={format_pvalue(anova_p)}{sig}")
    
    # Pairwise comparisons
    comparisons = [('control', 'plain', control_change, plain_change),
                   ('control', 'pt', control_change, pt_change),
                   ('plain', 'pt', plain_change, pt_change)]
    
    results['pairwise'] = {}
    for g1, g2, data1, data2 in comparisons:
        t_stat, p_value = ttest_ind(data1, data2)
        results['pairwise'][f'{g1}_vs_{g2}'] = {'t': t_stat, 'p': p_value}
        sig = "*" if p_value < 0.05 else ""
        print(f"  {g1} vs {g2}: t={t_stat:.3f}, p={format_pvalue(p_value)}{sig}")
    
    # Plot 1: RT by phase and group (line plot)
    fig, ax = plt.subplots(figsize=(5, 4))
    
    plot_data = []
    for group in ['control', 'plain', 'pt']:
        for phase in ['baseline', 'testing']:
            phase_data = subject_rt[(subject_rt['group'] == group) & (subject_rt['phase'] == phase)]
            plot_data.append({
                'Group': GROUP_LABELS[group],
                'Phase': phase.capitalize(),
                'RT (s)': phase_data['mean_rt'].mean(),
                'SE': phase_data['mean_rt'].std() / np.sqrt(len(phase_data))
            })
    
    plot_df = pd.DataFrame(plot_data)
    
    sns.lineplot(data=plot_df, x='Phase', y='RT (s)', hue='Group',
                 marker='o', palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']],
                 hue_order=[GROUP_LABELS[g] for g in ['control', 'plain', 'pt']], ax=ax)
    
    # Add error bars
    for i, group in enumerate(['control', 'plain', 'pt']):
        group_plot = plot_df[plot_df['Group'] == GROUP_LABELS[group]]
        ax.errorbar(group_plot['Phase'], group_plot['RT (s)'],
                    yerr=group_plot['SE'], fmt='none', color=GROUP_COLORS[group], capsize=3)
    
    ax.set_ylabel('Response Time (s)')
    ax.set_xlabel('')
    ax.legend(title='')
    
    viz_config.save_fig(os.path.join(plot_dir, 'rt_by_phase_group.pdf'))
    plt.close()
    
    # Plot 2: RT change distribution by group
    fig, ax = plt.subplots(figsize=(5, 4))
    
    change_plot_data = subject_rt_pivot[['group', 'rt_change']].copy()
    change_plot_data['Group'] = change_plot_data['group'].map(GROUP_LABELS)
    
    sns.boxplot(data=change_plot_data, x='Group', y='rt_change',
                order=[GROUP_LABELS[g] for g in ['control', 'plain', 'pt']],
                palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']], ax=ax)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7)
    ax.set_ylabel('RT Change (Testing - Baseline) (s)')
    ax.set_xlabel('')
    
    viz_config.save_fig(os.path.join(plot_dir, 'rt_change_boxplot.pdf'))
    plt.close()
    
    # Plot 3: Individual subject trajectories
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    
    for idx, group in enumerate(['control', 'plain', 'pt']):
        ax = axes[idx]
        group_pivot = subject_rt_pivot[subject_rt_pivot['group'] == group].dropna()
        
        for _, row in group_pivot.iterrows():
            ax.plot(['Baseline', 'Testing'], [row['baseline'], row['testing']],
                    color=GROUP_COLORS[group], alpha=0.2, linewidth=0.5)
        
        # Add mean line
        mean_baseline = group_pivot['baseline'].mean()
        mean_testing = group_pivot['testing'].mean()
        ax.plot(['Baseline', 'Testing'], [mean_baseline, mean_testing],
                color=GROUP_COLORS[group], linewidth=3, marker='o', markersize=8)
        
        ax.set_title(GROUP_LABELS[group])
        ax.set_ylabel('RT (s)' if idx == 0 else '')
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'rt_individual_trajectories.pdf'))
    plt.close()
    
    return results


def analysis2_speed_accuracy(df, plot_dir):
    """
    Analysis 2: Speed-Accuracy Tradeoff
    Examines relationship between RT and correctness
    """
    print("\n" + "="*60)
    print("ANALYSIS 2: Speed-Accuracy Tradeoff")
    print("="*60)
    
    os.makedirs(plot_dir, exist_ok=True)
    
    results = {'by_group_phase': {}, 'correlations': {}}
    
    # Compare RT for correct vs incorrect responses
    print("\n--- RT by Correctness ---")
    for group in ['control', 'plain', 'pt']:
        print(f"\n{group.upper()}:")
        results['by_group_phase'][group] = {}
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            correct_rt = phase_data[phase_data['correct'] == 1]['rt_sec']
            incorrect_rt = phase_data[phase_data['correct'] == 0]['rt_sec']
            
            if len(correct_rt) > 0 and len(incorrect_rt) > 0:
                t_stat, p_value = ttest_ind(correct_rt, incorrect_rt)
                
                results['by_group_phase'][group][phase] = {
                    'correct_mean': correct_rt.mean(),
                    'correct_std': correct_rt.std(),
                    'incorrect_mean': incorrect_rt.mean(),
                    'incorrect_std': incorrect_rt.std(),
                    't_stat': t_stat,
                    'p_value': p_value,
                    'n_correct': len(correct_rt),
                    'n_incorrect': len(incorrect_rt)
                }
                
                sig = "*" if p_value < 0.05 else ""
                print(f"  {phase.capitalize()}: Correct={correct_rt.mean():.2f}s, "
                      f"Incorrect={incorrect_rt.mean():.2f}s, "
                      f"diff={correct_rt.mean()-incorrect_rt.mean():+.2f}s, "
                      f"t={t_stat:.2f}, p={format_pvalue(p_value)}{sig}")
    
    # Per-subject correlation between RT and accuracy
    print("\n--- Per-Subject RT-Accuracy Correlation ---")
    for group in ['control', 'plain', 'pt']:
        results['correlations'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            # Calculate per-subject metrics
            subject_metrics = phase_data.groupby('subject').agg({
                'rt_sec': 'mean',
                'correct': 'mean'
            }).reset_index()
            subject_metrics.columns = ['subject', 'mean_rt', 'accuracy']
            
            # Correlation
            r, p = pearsonr(subject_metrics['mean_rt'], subject_metrics['accuracy'])
            results['correlations'][group][phase] = {'r': r, 'p': p, 'n': len(subject_metrics)}
            
            sig = "*" if p < 0.05 else ""
            print(f"  {phase.capitalize()}: r={r:.3f}, p={format_pvalue(p)}{sig} (n={len(subject_metrics)})")
    
    # Analyze error types: FN vs FP
    print("\n--- RT by Error Type ---")
    results['error_types'] = {}
    
    for group in ['control', 'plain', 'pt']:
        results['error_types'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            # False Negatives: true_label=1 (scam), predicted=0 (missed scam)
            fn_data = phase_data[(phase_data['true_label'] == 1) & (phase_data['predicted'] == 0)]
            # False Positives: true_label=0 (safe), predicted=1 (false alarm)
            fp_data = phase_data[(phase_data['true_label'] == 0) & (phase_data['predicted'] == 1)]
            # True Positives
            tp_data = phase_data[(phase_data['true_label'] == 1) & (phase_data['predicted'] == 1)]
            # True Negatives
            tn_data = phase_data[(phase_data['true_label'] == 0) & (phase_data['predicted'] == 0)]
            
            results['error_types'][group][phase] = {
                'FN_rt': fn_data['rt_sec'].mean() if len(fn_data) > 0 else np.nan,
                'FP_rt': fp_data['rt_sec'].mean() if len(fp_data) > 0 else np.nan,
                'TP_rt': tp_data['rt_sec'].mean() if len(tp_data) > 0 else np.nan,
                'TN_rt': tn_data['rt_sec'].mean() if len(tn_data) > 0 else np.nan,
                'n_FN': len(fn_data),
                'n_FP': len(fp_data),
                'n_TP': len(tp_data),
                'n_TN': len(tn_data)
            }
            
            print(f"  {phase.capitalize()}: TP={tp_data['rt_sec'].mean():.2f}s (n={len(tp_data)}), "
                  f"TN={tn_data['rt_sec'].mean():.2f}s (n={len(tn_data)}), "
                  f"FP={fp_data['rt_sec'].mean():.2f}s (n={len(fp_data)}), "
                  f"FN={fn_data['rt_sec'].mean():.2f}s (n={len(fn_data)})")
    
    # Plot 1: RT by correctness for each group
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    
    for idx, group in enumerate(['control', 'plain', 'pt']):
        ax = axes[idx]
        group_data = df[df['group'] == group].copy()
        group_data['Correct'] = group_data['correct'].map({1: 'Correct', 0: 'Incorrect'})
        group_data['Phase'] = group_data['phase'].str.capitalize()
        
        sns.barplot(data=group_data, x='Phase', y='rt_sec', hue='Correct',
                    palette=['#2ecc71', '#e74c3c'], ax=ax, errorbar='se', capsize=.2)
        
        ax.set_title(GROUP_LABELS[group])
        ax.set_ylabel('RT (s)' if idx == 0 else '')
        ax.set_xlabel('')
        if idx == 2:
            ax.legend(title='')
        else:
            ax.get_legend().remove()
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'rt_by_correctness.pdf'))
    plt.close()
    
    # Plot 2: RT by error type (testing phase only)
    fig, ax = plt.subplots(figsize=(8, 5))
    
    error_plot_data = []
    for group in ['control', 'plain', 'pt']:
        testing_data = df[(df['group'] == group) & (df['phase'] == 'testing')]
        
        for outcome, label in [('TP', 'True Positive'), ('TN', 'True Negative'),
                                ('FP', 'False Positive'), ('FN', 'False Negative')]:
            if outcome == 'TP':
                subset = testing_data[(testing_data['true_label'] == 1) & (testing_data['predicted'] == 1)]
            elif outcome == 'TN':
                subset = testing_data[(testing_data['true_label'] == 0) & (testing_data['predicted'] == 0)]
            elif outcome == 'FP':
                subset = testing_data[(testing_data['true_label'] == 0) & (testing_data['predicted'] == 1)]
            else:  # FN
                subset = testing_data[(testing_data['true_label'] == 1) & (testing_data['predicted'] == 0)]
            
            if len(subset) > 0:
                error_plot_data.append({
                    'Group': GROUP_LABELS[group],
                    'Outcome': label,
                    'RT (s)': subset['rt_sec'].mean(),
                    'SE': subset['rt_sec'].std() / np.sqrt(len(subset))
                })
    
    error_df = pd.DataFrame(error_plot_data)
    
    outcome_colors = {'True Positive': '#27ae60', 'True Negative': '#3498db',
                      'False Positive': '#e67e22', 'False Negative': '#c0392b'}
    
    sns.barplot(data=error_df, x='Group', y='RT (s)', hue='Outcome',
                palette=outcome_colors, ax=ax)
    ax.set_xlabel('')
    ax.legend(title='', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    
    viz_config.save_fig(os.path.join(plot_dir, 'rt_by_error_type.pdf'))
    plt.close()
    
    # Plot 3: Scatter plot of subject-level RT vs Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    for idx, phase in enumerate(['baseline', 'testing']):
        ax = axes[idx]
        
        for group in ['control', 'plain', 'pt']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            subject_metrics = phase_data.groupby('subject').agg({
                'rt_sec': 'mean',
                'correct': 'mean'
            }).reset_index()
            
            ax.scatter(subject_metrics['rt_sec'], subject_metrics['correct'],
                       color=GROUP_COLORS[group], alpha=0.5, label=GROUP_LABELS[group], s=30)
        
        ax.set_xlabel('Mean RT (s)')
        ax.set_ylabel('Accuracy' if idx == 0 else '')
        ax.set_title(phase.capitalize())
        ax.set_ylim(0.3, 1.05)
        if idx == 1:
            ax.legend(title='')
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'rt_accuracy_scatter.pdf'))
    plt.close()
    
    return results


def analysis5_rt_confidence(df, plot_dir):
    """
    Analysis 5: RT × Confidence Interaction
    Examines relationship between RT, confidence, and accuracy
    """
    print("\n" + "="*60)
    print("ANALYSIS 5: RT × Confidence Interaction")
    print("="*60)
    
    os.makedirs(plot_dir, exist_ok=True)
    
    results = {'rt_confidence_corr': {}, 'calibration': {}}
    
    # RT-Confidence correlation
    print("\n--- RT-Confidence Correlation ---")
    for group in ['control', 'plain', 'pt']:
        results['rt_confidence_corr'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            r, p = pearsonr(phase_data['rt_sec'], phase_data['confidence'])
            results['rt_confidence_corr'][group][phase] = {'r': r, 'p': p, 'n': len(phase_data)}
            
            sig = "*" if p < 0.05 else ""
            print(f"  {phase.capitalize()}: r={r:.3f}, p={format_pvalue(p)}{sig}")
    
    # Calibration analysis: High confidence should correlate with correctness
    print("\n--- Confidence Calibration (High Conf → Correct?) ---")
    
    # Bin confidence into low/medium/high
    df['conf_bin'] = pd.cut(df['confidence'], bins=[0, 33, 66, 100], 
                            labels=['Low', 'Medium', 'High'])
    
    for group in ['control', 'plain', 'pt']:
        results['calibration'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            calibration = phase_data.groupby('conf_bin', observed=True).agg({
                'correct': 'mean',
                'rt_sec': 'mean',
                'subject': 'count'
            }).reset_index()
            calibration.columns = ['Confidence', 'Accuracy', 'RT', 'Count']
            
            results['calibration'][group][phase] = calibration.to_dict('records')
            
            print(f"  {phase.capitalize()}:")
            for _, row in calibration.iterrows():
                print(f"    {row['Confidence']}: Acc={row['Accuracy']:.3f}, RT={row['RT']:.2f}s, n={row['Count']}")
    
    # Compute "calibration score" - correlation between confidence and correctness per subject
    print("\n--- Per-Subject Calibration (Conf-Correct Correlation) ---")
    results['subject_calibration'] = {}
    
    for group in ['control', 'plain', 'pt']:
        results['subject_calibration'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            subject_calibrations = []
            for subject in phase_data['subject'].unique():
                subj_data = phase_data[phase_data['subject'] == subject]
                if len(subj_data) >= 4:  # Need minimum trials for correlation
                    r, _ = spearmanr(subj_data['confidence'], subj_data['correct'])
                    if not np.isnan(r):
                        subject_calibrations.append(r)
            
            mean_cal = np.mean(subject_calibrations) if subject_calibrations else np.nan
            std_cal = np.std(subject_calibrations) if subject_calibrations else np.nan
            
            results['subject_calibration'][group][phase] = {
                'mean': mean_cal,
                'std': std_cal,
                'n': len(subject_calibrations)
            }
            
            print(f"  {phase.capitalize()}: Mean calibration r={mean_cal:.3f} ± {std_cal:.3f}")
    
    # Compare calibration improvement across groups
    print("\n--- Calibration Change (Testing - Baseline) ---")
    calibration_changes = {}
    for group in ['control', 'plain', 'pt']:
        baseline_cal = results['subject_calibration'][group]['baseline']['mean']
        testing_cal = results['subject_calibration'][group]['testing']['mean']
        change = testing_cal - baseline_cal
        calibration_changes[group] = change
        print(f"  {group.upper()}: {change:+.3f}")
    
    # "Optimal" decision metric: Fast + Confident + Correct
    print("\n--- Optimal Decision Rate (Fast + Confident + Correct) ---")
    results['optimal_decisions'] = {}
    
    # Define thresholds
    rt_median = df['rt_sec'].median()
    conf_threshold = 66  # High confidence
    
    for group in ['control', 'plain', 'pt']:
        results['optimal_decisions'][group] = {}
        print(f"\n{group.upper()}:")
        
        for phase in ['baseline', 'testing']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            
            # Optimal: fast (below median), confident (>66), correct
            optimal = phase_data[
                (phase_data['rt_sec'] <= rt_median) & 
                (phase_data['confidence'] >= conf_threshold) & 
                (phase_data['correct'] == 1)
            ]
            
            optimal_rate = len(optimal) / len(phase_data) if len(phase_data) > 0 else 0
            results['optimal_decisions'][group][phase] = {
                'rate': optimal_rate,
                'n_optimal': len(optimal),
                'n_total': len(phase_data)
            }
            
            print(f"  {phase.capitalize()}: {optimal_rate*100:.1f}% optimal decisions "
                  f"({len(optimal)}/{len(phase_data)})")
    
    # Statistical tests for optimal decision rate
    from scipy.stats import chi2_contingency, fisher_exact
    
    # Within-group: McNemar's test (paired) - comparing baseline vs testing
    print("\n--- Within-Group: Baseline vs Testing (Per-Subject Paired Test) ---")
    results['optimal_within_group'] = {}
    
    for group in ['control', 'plain', 'pt']:
        group_data = df[df['group'] == group].copy()
        
        # Calculate per-subject optimal rate for each phase
        subject_optimal = []
        for subject in group_data['subject'].unique():
            subj_data = group_data[group_data['subject'] == subject]
            
            for phase in ['baseline', 'testing']:
                phase_subj = subj_data[subj_data['phase'] == phase]
                if len(phase_subj) > 0:
                    optimal_count = ((phase_subj['rt_sec'] <= rt_median) & 
                                     (phase_subj['confidence'] >= conf_threshold) & 
                                     (phase_subj['correct'] == 1)).sum()
                    optimal_rate = optimal_count / len(phase_subj)
                    subject_optimal.append({
                        'subject': subject,
                        'phase': phase,
                        'optimal_rate': optimal_rate,
                        'n_optimal': optimal_count,
                        'n_total': len(phase_subj)
                    })
        
        subj_opt_df = pd.DataFrame(subject_optimal)
        subj_pivot = subj_opt_df.pivot(index='subject', columns='phase', values='optimal_rate').dropna()
        
        # Paired t-test on per-subject optimal rates
        t_stat, p_value = ttest_rel(subj_pivot['testing'], subj_pivot['baseline'])
        
        baseline_mean = subj_pivot['baseline'].mean()
        testing_mean = subj_pivot['testing'].mean()
        change = testing_mean - baseline_mean
        
        results['optimal_within_group'][group] = {
            'baseline_mean': baseline_mean,
            'testing_mean': testing_mean,
            'change': change,
            't_stat': t_stat,
            'p_value': p_value,
            'n': len(subj_pivot)
        }
        
        sig = "*" if p_value < 0.05 else ""
        print(f"  {group.upper()}: {baseline_mean*100:.1f}% → {testing_mean*100:.1f}% "
              f"(Δ={change*100:+.1f}pp), t={t_stat:.3f}, p={format_pvalue(p_value)}{sig}")
    
    # Between-group: Compare optimal rate changes
    print("\n--- Between-Group: Comparison of Optimal Rate Change ---")
    
    # Collect per-subject changes for each group
    group_changes = {}
    for group in ['control', 'plain', 'pt']:
        group_data = df[df['group'] == group].copy()
        
        subject_changes = []
        for subject in group_data['subject'].unique():
            subj_data = group_data[group_data['subject'] == subject]
            
            rates = {}
            for phase in ['baseline', 'testing']:
                phase_subj = subj_data[subj_data['phase'] == phase]
                if len(phase_subj) > 0:
                    optimal_count = ((phase_subj['rt_sec'] <= rt_median) & 
                                     (phase_subj['confidence'] >= conf_threshold) & 
                                     (phase_subj['correct'] == 1)).sum()
                    rates[phase] = optimal_count / len(phase_subj)
            
            if 'baseline' in rates and 'testing' in rates:
                subject_changes.append(rates['testing'] - rates['baseline'])
        
        group_changes[group] = subject_changes
    
    # ANOVA on changes
    f_stat, anova_p = f_oneway(group_changes['control'], group_changes['plain'], group_changes['pt'])
    results['optimal_between_group'] = {'anova': {'F': f_stat, 'p': anova_p}}
    sig = "*" if anova_p < 0.05 else ""
    print(f"  ANOVA on optimal rate change: F={f_stat:.3f}, p={format_pvalue(anova_p)}{sig}")
    
    # Pairwise comparisons
    results['optimal_between_group']['pairwise'] = {}
    comparisons = [('control', 'plain'), ('control', 'pt'), ('plain', 'pt')]
    for g1, g2 in comparisons:
        t_stat, p_value = ttest_ind(group_changes[g1], group_changes[g2])
        results['optimal_between_group']['pairwise'][f'{g1}_vs_{g2}'] = {'t': t_stat, 'p': p_value}
        sig = "*" if p_value < 0.05 else ""
        print(f"  {g1} vs {g2}: t={t_stat:.3f}, p={format_pvalue(p_value)}{sig}")
    
    # Chi-square test on testing phase optimal counts (between groups)
    print("\n--- Between-Group: Testing Phase Optimal Rate (Chi-Square) ---")
    
    contingency_optimal = []
    for group in ['control', 'plain', 'pt']:
        n_opt = results['optimal_decisions'][group]['testing']['n_optimal']
        n_total = results['optimal_decisions'][group]['testing']['n_total']
        contingency_optimal.append([n_opt, n_total - n_opt])
    
    chi2, chi_p, dof, expected = chi2_contingency(contingency_optimal)
    results['optimal_between_group']['chi_square_testing'] = {'chi2': chi2, 'p': chi_p, 'dof': dof}
    sig = "*" if chi_p < 0.05 else ""
    print(f"  Chi-square test (testing phase): χ²={chi2:.3f}, df={dof}, p={format_pvalue(chi_p)}{sig}")
    
    # Plot 1: RT vs Confidence scatter by group
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    
    for idx, group in enumerate(['control', 'plain', 'pt']):
        ax = axes[idx]
        group_data = df[(df['group'] == group) & (df['phase'] == 'testing')]
        
        # Color by correctness
        colors = group_data['correct'].map({1: '#2ecc71', 0: '#e74c3c'})
        ax.scatter(group_data['confidence'], group_data['rt_sec'], 
                   c=colors, alpha=0.3, s=20)
        
        ax.set_xlabel('Confidence')
        ax.set_ylabel('RT (s)' if idx == 0 else '')
        ax.set_title(GROUP_LABELS[group])
        ax.set_xlim(0, 105)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', alpha=0.5, label='Correct'),
                       Patch(facecolor='#e74c3c', alpha=0.5, label='Incorrect')]
    axes[2].legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'rt_confidence_scatter.pdf'))
    plt.close()
    
    # Plot 2: Calibration curves (accuracy by confidence bin)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    
    for idx, phase in enumerate(['baseline', 'testing']):
        ax = axes[idx]
        
        for group in ['control', 'plain', 'pt']:
            phase_data = df[(df['group'] == group) & (df['phase'] == phase)]
            calibration = phase_data.groupby('conf_bin', observed=True)['correct'].mean()
            
            ax.plot(['Low', 'Medium', 'High'], 
                    [calibration.get('Low', np.nan), calibration.get('Medium', np.nan), 
                     calibration.get('High', np.nan)],
                    marker='o', color=GROUP_COLORS[group], label=GROUP_LABELS[group])
        
        # Perfect calibration line
        ax.plot(['Low', 'Medium', 'High'], [0.165, 0.5, 0.835], 
                'k--', alpha=0.3, label='Perfect')
        
        ax.set_xlabel('Confidence Level')
        ax.set_ylabel('Accuracy' if idx == 0 else '')
        ax.set_title(phase.capitalize())
        ax.set_ylim(0.4, 1.0)
        if idx == 1:
            ax.legend(title='')
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'calibration_curves.pdf'))
    plt.close()
    
    # Plot 3: RT by confidence bin
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    
    for idx, phase in enumerate(['baseline', 'testing']):
        ax = axes[idx]
        phase_data = df[df['phase'] == phase].copy()
        phase_data['Group'] = phase_data['group'].map(GROUP_LABELS)
        
        sns.barplot(data=phase_data, x='conf_bin', y='rt_sec', hue='Group',
                    palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']],
                    hue_order=[GROUP_LABELS[g] for g in ['control', 'plain', 'pt']],
                    ax=ax, errorbar='se', capsize=.2)
        
        ax.set_xlabel('Confidence Level')
        ax.set_ylabel('RT (s)' if idx == 0 else '')
        ax.set_title(phase.capitalize())
        if idx == 0:
            ax.get_legend().remove()
        else:
            ax.legend(title='')
    
    plt.tight_layout()
    viz_config.save_fig(os.path.join(plot_dir, 'rt_by_confidence_bin.pdf'))
    plt.close()
    
    # Plot 4: Optimal decision rate comparison
    fig, ax = plt.subplots(figsize=(6, 4))
    
    optimal_plot_data = []
    for group in ['control', 'plain', 'pt']:
        for phase in ['baseline', 'testing']:
            optimal_plot_data.append({
                'Group': GROUP_LABELS[group],
                'Phase': phase.capitalize(),
                'Optimal Rate': results['optimal_decisions'][group][phase]['rate'] * 100
            })
    
    optimal_df = pd.DataFrame(optimal_plot_data)
    
    sns.barplot(data=optimal_df, x='Phase', y='Optimal Rate', hue='Group',
                palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']],
                hue_order=[GROUP_LABELS[g] for g in ['control', 'plain', 'pt']],
                ax=ax)
    
    ax.set_ylabel('Optimal Decision Rate (%)')
    ax.set_xlabel('')
    ax.legend(title='')
    
    viz_config.save_fig(os.path.join(plot_dir, 'optimal_decision_rate.pdf'))
    plt.close()
    
    return results


def main():
    # Load data
    print("Loading data...")
    plain_df = load_group_data('plainv2')
    control_df = load_group_data('control')
    pt_df = load_group_data('ptv1')
    
    # Remove incomplete subjects
    plain_df = plain_df[~plain_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    control_df = control_df[~control_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    pt_df = pt_df[~pt_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    
    # Preprocess data
    print("\nPreprocessing RT data...")
    df = preprocess_rt_data(control_df, plain_df, pt_df)
    
    print(f"\nTotal trials for analysis: {len(df)}")
    print(f"RT range: {df['rt_sec'].min():.2f}s - {df['rt_sec'].max():.2f}s")
    print(f"RT median: {df['rt_sec'].median():.2f}s")
    
    # Run analyses
    base_dir = "user_study/results/rt_analysis/"
    
    results1 = analysis1_rt_learning(df, os.path.join(base_dir, "analysis1_learning"))
    results2 = analysis2_speed_accuracy(df, os.path.join(base_dir, "analysis2_speed_accuracy"))
    results5 = analysis5_rt_confidence(df, os.path.join(base_dir, "analysis5_confidence"))
    
    # Save all results
    all_results = {
        'analysis1_rt_learning': results1,
        'analysis2_speed_accuracy': results2,
        'analysis5_rt_confidence': results5
    }
    
    results_path = os.path.join(base_dir, 'all_rt_results.json')
    os.makedirs(base_dir, exist_ok=True)
    
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(i) for i in obj]
        return obj
    
    with open(results_path, 'w') as f:
        json.dump(convert_numpy(all_results), f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"All results saved to: {results_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()