import pandas as pd
import numpy as np
import os
import json
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from copy import deepcopy

import config.viz_config as viz_config
from user_study.pre_post_accuracy_analysis import modeling_pre_train_acc

viz_config.set_paper_style()

PALETTE_COLORS = sns.color_palette("colorblind", n_colors=3)
GROUP_COLORS = {
    'control': PALETTE_COLORS[0],
    'plain': PALETTE_COLORS[1], 
    'pt': PALETTE_COLORS[2]
}
GROUP_COLORS_UPPER = {k.upper(): v for k, v in GROUP_COLORS.items()}

# subjects with less than 16 trials, excluded from analysis
INCOMPLETE_SUBJECTS = ['6xx3gg2', 'a21b9t8']
TOTAL_SUBJECTS = 196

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

def rq1_accuracy(control_df, plain_df, pt_df, demographic_dict, plot_dir):
    """compute accuracy related metrics for RQ1"""
    cols = ['subject', 'rt', 'trial_type', 'trial_index',
            'choice', 'confidence', 'correct', 'message_id', 'true_label']
    
    # Validate total subjects across all groups
    control_df = deepcopy(control_df)
    plain_df = deepcopy(plain_df)
    pt_df = deepcopy(pt_df)
    all_subjects = set()
    for df in [control_df, plain_df, pt_df]:
        all_subjects.update(df['subject'].unique())
    total_subjects = len(all_subjects)
    print(f"Total unique subjects: {total_subjects} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects == TOTAL_SUBJECTS, f"Subject count mismatch: {total_subjects} != {TOTAL_SUBJECTS}"
    group_names = ['control', 'plain', 'pt']
    all_results = {}
    
    total_subjects_after_dedup = 0
    for group_name, df in zip(group_names, [control_df, plain_df, pt_df]):
        df = df.copy()
        df['true_label'] = df['message_type'].combine_first(df['true_label'])
        df = df[df.trial_type.isin(['html-slider-response'])][cols].copy()
        before_dedup = len(df)
        df = df.drop_duplicates()
        after_dedup = len(df)
        n_subjects = df['subject'].nunique()
        n_trials = df['trial_index'].nunique()
        total_subjects_after_dedup += n_subjects
        print(f"  {group_name}: {before_dedup} -> {after_dedup} rows after dedup, "
              f"{n_subjects} subjects, {n_trials} unique trials")
        df.loc[df['trial_index'].between(4, 11), 'phase'] = 'baseline'
        df.loc[df['trial_index'].between(24, 31), 'phase'] = 'testing'
        
        # Convert choice to predicted label (1 = scam, 0 = safe)
        df['predicted'] = (df['choice'] == 'Report Scam').astype(int)
        df['true_label'] = df['true_label'].astype(int)
        
        # Calculate per-subject, per-phase metrics
        def calc_subject_metrics(group):
            y_true = group['true_label'].values
            y_pred = group['predicted'].values
            
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            tn = ((y_pred == 0) & (y_true == 0)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            
            accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else np.nan
            f1 = f1_score(y_true, y_pred, zero_division=0)
            fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
            fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
            confidence = group['confidence'].mean()
            
            return pd.Series({
                'accuracy': accuracy,
                'F1': f1,
                'FPR': fpr,
                'FNR': fnr,
                'confidence': confidence
            })
        
        subject_phase_metrics = df.groupby(['subject', 'phase']).apply(calc_subject_metrics, include_groups=False).reset_index()
        subject_phase_metrics = subject_phase_metrics.pivot(index='subject', columns='phase')
        
        metrics = {}
        for metric in ['accuracy', 'F1', 'FPR', 'FNR', 'confidence']:
            baseline_vals = subject_phase_metrics[(metric, 'baseline')].dropna()
            testing_vals = subject_phase_metrics[(metric, 'testing')].dropna()
            
            # Align subjects for paired t-test
            common_subjects = baseline_vals.index.intersection(testing_vals.index)
            baseline_aligned = baseline_vals.loc[common_subjects]
            testing_aligned = testing_vals.loc[common_subjects]
            
            t_stat, p_value = ttest_rel(testing_aligned, baseline_aligned)
            
            metrics[metric] = {
                'baseline_mean': baseline_aligned.mean(),
                'baseline_std': baseline_aligned.std(),
                'testing_mean': testing_aligned.mean(),
                'testing_std': testing_aligned.std(),
                't_stat': t_stat,
                'p_value': p_value,
                'n': len(common_subjects)
            }
        
        all_results[group_name] = metrics
    
    # Verify total subjects after deduplication
    print(f"\nTotal subjects after dedup: {total_subjects_after_dedup} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects_after_dedup == TOTAL_SUBJECTS, \
        f"Subject count after dedup mismatch: {total_subjects_after_dedup} != {TOTAL_SUBJECTS}"
    
    for group_name, metrics in all_results.items():
        # Print results for this group
        print(f"\n{'='*50}")
        print(f"Group: {group_name.upper()}")
        print(f"{'='*50}")
        for metric, vals in metrics.items():
            sig = "*" if vals['p_value'] < 0.05 else ""
            print(f"{metric:12}: baseline={vals['baseline_mean']:.3f}±{vals['baseline_std']:.3f}, "
                  f"testing={vals['testing_mean']:.3f}±{vals['testing_std']:.3f}, "
                  f"t={vals['t_stat']:.3f}, p={vals['p_value']:.4f}{sig}")

    # Create output directory if it doesn't exist
    os.makedirs(plot_dir, exist_ok=True)
    
    # Prepare data for plotting
    plot_data = []
    for group_name, metrics in all_results.items():
        for metric_name in ['accuracy', 'F1']:
            plot_data.append({
                'Group': group_name.upper(),
                'Phase': 'Baseline',
                'Metric': metric_name,
                'Value': metrics[metric_name]['baseline_mean'],
                'Std': metrics[metric_name]['baseline_std']
            })
            plot_data.append({
                'Group': group_name.upper(),
                'Phase': 'Testing',
                'Metric': metric_name,
                'Value': metrics[metric_name]['testing_mean'],
                'Std': metrics[metric_name]['testing_std']
            })
    
    plot_df = pd.DataFrame(plot_data)


    # Plot Accuracy
    fig, ax = plt.subplots()
    acc_df = plot_df[plot_df['Metric'] == 'accuracy']
    sns.lineplot(data=acc_df, x='Phase', y='Value', hue='Group', 
                 marker='o', palette=GROUP_COLORS_UPPER, ax=ax)
    # Add error bars
    for group in acc_df['Group'].unique():
        group_data = acc_df[acc_df['Group'] == group]
        ax.errorbar(group_data['Phase'], group_data['Value'], 
                    yerr=group_data['Std'], fmt='none', color=GROUP_COLORS_UPPER[group], capsize=3, alpha=0.7)
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('')
    ax.legend(title='')
    viz_config.save_fig(os.path.join(plot_dir, 'accuracy_comparison.pdf'))
    plt.close()
    
    # Plot F1
    fig, ax = plt.subplots()
    f1_df = plot_df[plot_df['Metric'] == 'F1']
    sns.lineplot(data=f1_df, x='Phase', y='Value', hue='Group', 
                 marker='o', palette=GROUP_COLORS_UPPER, ax=ax)
    # Add error bars
    for group in f1_df['Group'].unique():
        group_data = f1_df[f1_df['Group'] == group]
        ax.errorbar(group_data['Phase'], group_data['Value'], 
                    yerr=group_data['Std'], fmt='none', color=GROUP_COLORS_UPPER[group], capsize=3, alpha=0.7)
    ax.set_ylabel('F1 Score')
    ax.set_xlabel('')
    ax.legend(title='')
    viz_config.save_fig(os.path.join(plot_dir, 'f1_comparison.pdf'))
    plt.close()
    
    # Compute per-subject accuracy scores across all groups for demographic analysis
    all_subject_metrics = []
    for group_name, df in zip(group_names, [control_df, plain_df, pt_df]):
        df = df.copy()
        df['true_label'] = df['message_type'].combine_first(df['true_label'])
        df = df[df.trial_type.isin(['html-slider-response'])][cols].copy()
        df = df.drop_duplicates()
        df.loc[df['trial_index'].between(4, 11), 'phase'] = 'baseline'
        df.loc[df['trial_index'].between(24, 31), 'phase'] = 'testing'
        df['predicted'] = (df['choice'] == 'Report Scam').astype(int)
        df['true_label'] = df['true_label'].astype(int)
        
        for subject in df['subject'].unique():
            subject_data = df[df['subject'] == subject]
            for phase in ['baseline', 'testing']:
                phase_data = subject_data[subject_data['phase'] == phase]
                if len(phase_data) > 0:
                    y_true = phase_data['true_label'].values
                    y_pred = phase_data['predicted'].values
                    accuracy = (y_true == y_pred).mean()
                    all_subject_metrics.append({
                        'subject': subject,
                        'group': group_name,
                        'phase': phase,
                        'accuracy': accuracy
                    })
    
    subject_metrics_df = pd.DataFrame(all_subject_metrics)
    
    # # Map demographics to subjects
    # def get_age_group(age_str):
    #     age = int(age_str)
    #     if age < 26:
    #         return '18-25'
    #     elif age < 36:
    #         return '26-35'
    #     elif age < 46:
    #         return '36-45'
    #     elif age < 56:
    #         return '46-55'
    #     elif age < 66:
    #         return '56-65'
    #     else:
    #         return '66+'
    
    # age_group_order = ['18-25', '26-35', '36-45', '46-55', '56-65', '66+']
    def get_age_group(age_str):
        age = int(age_str)
        if age < 60:
            return 'young'
        else:
            return 'old'
    
    age_group_order = ['young', 'old']
    education_order = ['bachelor', 'highschool', 'college', 'graduate']
    education_labels = {'bachelor': 'Bachelor', 'highschool': 'High School', 'college': 'College', 'graduate': 'Graduate'}
    


    subject_demographics = []
    for subject, demo in demographic_dict.items():
        if isinstance(demo, dict) and 'age' in demo and 'education' in demo:
            subject_demographics.append({
                'subject': subject,
                'age': int(demo['age']),
                'age_group': get_age_group(demo['age']),
                'education': demo['education']
            })
    demo_df = pd.DataFrame(subject_demographics)
    
    # Merge accuracy scores with demographics
    metrics_demo_df = subject_metrics_df.merge(demo_df, on='subject', how='inner')
    
    
    # SEPARATE LOGIC FOR BASELINE VS TESTING
    
    # A. Baseline: POOL ALL GROUPS (since treatment hasn't happened yet)
    baseline_data = metrics_demo_df[metrics_demo_df['phase'] == 'baseline']

    # B. Testing: KEEP SPLIT by group
    testing_data = metrics_demo_df[metrics_demo_df['phase'] == 'testing']

    # DEBUG: Distribution of accuracy by age group
    g = sns.displot(data=baseline_data, x='accuracy', row='age_group',
                    row_order=age_group_order, kde=True, bins=10,
                    height=1.5, aspect=4, facet_kws={'sharex': True, 'sharey': False})
    g.set_axis_labels('Accuracy', 'Count')
    g.set_titles('{row_name}')
    g.figure.suptitle('Distribution of Baseline Accuracy by Age Group', y=1.02)
    
    viz_config.save_fig(os.path.join(plot_dir, 'debug_accuracy_dist_by_age.pdf'))
    plt.close()

    fig, ax = plt.subplots(figsize=(3.33, 3.33/1.618))
    
    # Plot single bar per age group (Pooled)
    bp = sns.barplot(data=baseline_data, x='age_group', y='accuracy', 
                     color=PALETTE_COLORS[0], alpha=0.9, ax=ax, errorbar='se', capsize=.2, order=age_group_order)
    
    overall_mean = baseline_data['accuracy'].mean()
    ax.axhline(y=overall_mean, color='r', linestyle='--', linewidth=2, label=f'Mean: {overall_mean:.2f}')
    
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Age Group')
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    
    
    viz_config.save_fig(os.path.join(plot_dir, 'accuracy_by_age_baseline_pooled.pdf'))
    plt.close()

    # Scatter plot: Age vs Accuracy (Baseline, Pooled)
    fig, ax = plt.subplots(figsize=(3.33, 3.33/1.618))
    sns.regplot(data=baseline_data, x='age', y='accuracy', 
                scatter_kws={'alpha': 0.5, 's': 30}, 
                line_kws={'color': 'red'}, ax=ax, order=2)
    ax.set_xlabel('Age')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0.4, 1.05)
    viz_config.save_fig(os.path.join(plot_dir, 'accuracy_vs_age_scatter_baseline.pdf'))
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    
    group_labels = {'control': 'Control', 'plain': 'Plain', 'pt': 'PT'}
    
    # Map group names to display labels
    testing_data_labeled = testing_data.copy()
    testing_data_labeled['group'] = testing_data_labeled['group'].map(group_labels)
    
    sns.barplot(data=testing_data_labeled, x='age_group', y='accuracy', hue='group',
                palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']], 
                alpha=0.9, ax=ax, errorbar='se', capsize=.2, order=age_group_order,
                hue_order=[group_labels[g] for g in ['control', 'plain', 'pt']])
    
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Age Group')
    ax.legend(title='')
    
    
    viz_config.save_fig(os.path.join(plot_dir, 'accuracy_by_age_testing.pdf'))
    plt.close()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    
    edu_plot_data = metrics_demo_df[metrics_demo_df['education'].isin(education_order)].copy()
    # Map group and education names to display labels
    edu_plot_data['group'] = edu_plot_data['group'].map(group_labels)
    edu_plot_data['education'] = edu_plot_data['education'].map(education_labels)
    
    for idx, phase in enumerate(['baseline', 'testing']):
        ax = axes[idx]
        phase_data = edu_plot_data[edu_plot_data['phase'] == phase]
        
        sns.barplot(data=phase_data, x='education', y='accuracy', hue='group',
                    palette=[GROUP_COLORS[g] for g in ['control', 'plain', 'pt']], 
                    alpha=0.8, ax=ax, errorbar='se', capsize=.2,
                    order=[education_labels[e] for e in education_order],
                    hue_order=[group_labels[g] for g in ['control', 'plain', 'pt']])
        
        ax.set_ylabel('Accuracy' if idx == 0 else '')
        ax.set_xlabel('Education')
        ax.set_title(phase.capitalize())
        if idx == 1:
            ax.legend(title='')
        else:
            ax.get_legend().remove()
    
    
    viz_config.save_fig(os.path.join(plot_dir, 'accuracy_by_education.pdf'))
    plt.close()
    
    results_path = os.path.join(plot_dir, 'rq1_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to: {results_path}")


    return all_results


def rq3_usefullness_and_trust(control_df, plain_df, pt_df, plot_dir):
    """compute usefulness and trust related metrics for RQ3"""
    from scipy.stats import kruskal, mannwhitneyu
    
    q_mapping = {"Q0": "helpfulness", "Q1": "understanding", "Q2": "trustworthiness"}
    q_labels = {"helpfulness": "Helpfulness", "understanding": "Understanding", "trustworthiness": "Trustworthiness"}
    
    os.makedirs(plot_dir, exist_ok=True)
    
    # Validate total subjects across all groups
    control_df = deepcopy(control_df)
    plain_df = deepcopy(plain_df)
    pt_df = deepcopy(pt_df)
    all_subjects = set()
    for df in [control_df, plain_df, pt_df]:
        all_subjects.update(df['subject'].unique())
    total_subjects = len(all_subjects)
    print(f"Total unique subjects: {total_subjects} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects == TOTAL_SUBJECTS, f"Subject count mismatch: {total_subjects} != {TOTAL_SUBJECTS}"
    
    # Extract Likert responses for each group
    group_names = ['control', 'plain', 'pt']
    group_labels = {'control': 'Control', 'plain': 'Plain', 'pt': 'PT'}
    all_likert_data = []
    
    total_subjects_after_dedup = 0
    for group_name, df in zip(group_names, [control_df, plain_df, pt_df]):
        likert_df = df[(df['trial_type'] == 'survey-likert') & (df['trial_index'] == 32)].copy()
        before_dedup = len(likert_df)
        likert_df = likert_df.drop_duplicates(subset=['subject'])
        after_dedup = len(likert_df)
        total_subjects_after_dedup += after_dedup
        print(f"  {group_name}: {before_dedup} -> {after_dedup} Likert responses after dedup")
        
        for _, row in likert_df.iterrows():
            response = row['response']
            if isinstance(response, dict):
                record = {'subject': row['subject'], 'group': group_name}
                for q_key, q_name in q_mapping.items():
                    record[q_name] = response.get(q_key, np.nan)
                all_likert_data.append(record)
    
    likert_results_df = pd.DataFrame(all_likert_data)
    
    # Verify total subjects after deduplication
    print(f"\nTotal subjects after dedup: {total_subjects_after_dedup} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects_after_dedup == TOTAL_SUBJECTS, \
        f"Subject count after dedup mismatch: {total_subjects_after_dedup} != {TOTAL_SUBJECTS}"
    
    print(f"Total Likert responses: {len(likert_results_df)}")
    print(f"Per group: {likert_results_df.groupby('group').size().to_dict()}")
    
    # Compute statistics for each metric
    all_results = {}
    
    for metric in q_mapping.values():
        print(f"\n{'='*50}")
        print(f"Metric: {metric.upper()}")
        print(f"{'='*50}")
        
        metric_results = {'groups': {}}
        
        # Per-group statistics
        for group in group_names:
            group_data = likert_results_df[likert_results_df['group'] == group][metric].dropna()
            metric_results['groups'][group] = {
                'mean': group_data.mean(),
                'std': group_data.std(),
                'median': group_data.median(),
                'n': len(group_data)
            }
            print(f"  {group.upper()}: mean={group_data.mean():.3f}±{group_data.std():.3f}, "
                  f"median={group_data.median():.1f}, n={len(group_data)}")
        
        # Kruskal-Wallis test (non-parametric comparison of 3+ groups)
        groups_data = [likert_results_df[likert_results_df['group'] == g][metric].dropna() 
                       for g in group_names]
        h_stat, kw_p = kruskal(*groups_data)
        metric_results['kruskal_wallis'] = {'H': h_stat, 'p': kw_p}
        sig = "*" if kw_p < 0.05 else ""
        print(f"  Kruskal-Wallis: H={h_stat:.3f}, p={kw_p:.4f}{sig}")
        
        # Pairwise Mann-Whitney U tests
        metric_results['pairwise'] = {}
        comparisons = [('control', 'plain'), ('control', 'pt'), ('plain', 'pt')]
        for g1, g2 in comparisons:
            data1 = likert_results_df[likert_results_df['group'] == g1][metric].dropna()
            data2 = likert_results_df[likert_results_df['group'] == g2][metric].dropna()
            u_stat, mw_p = mannwhitneyu(data1, data2, alternative='two-sided')
            metric_results['pairwise'][f'{g1}_vs_{g2}'] = {'U': u_stat, 'p': mw_p}
            sig = "*" if mw_p < 0.05 else ""
            print(f"    {g1} vs {g2}: U={u_stat:.1f}, p={mw_p:.4f}{sig}")
        
        all_results[metric] = metric_results
    
    # Prepare data for plotting
    plot_data = []
    for _, row in likert_results_df.iterrows():
        for metric in q_mapping.values():
            plot_data.append({
                'Group': group_labels[row['group']],
                'Metric': q_labels[metric],
                'Rating': row[metric],
                'group_key': row['group']
            })
    plot_df = pd.DataFrame(plot_data)
    
    # Bar plot comparing groups for each metric
    fig, axes = plt.subplots(1, 3, figsize=(17, 17/1.618), sharey=True)
    
    for idx, metric in enumerate(q_mapping.values()):
        ax = axes[idx]
        metric_data = plot_df[plot_df['Metric'] == q_labels[metric]]
        
        sns.barplot(data=metric_data, x='Group', y='Rating',
                    order=[group_labels[g] for g in group_names],
                    palette=[GROUP_COLORS[g] for g in group_names], hue='Group',
                    saturation=1, ax=ax, errorbar='se', capsize=.2)
        
        ax.set_ylabel('Rating (1-5)' if idx == 0 else '')
        ax.set_xlabel('')
        ax.set_title(q_labels[metric])
        ax.set_ylim(1, 5)
    
    
    viz_config.save_fig(os.path.join(plot_dir, 'likert_by_group.pdf'))
    plt.close()
    
    # Combined grouped bar plot
    fig, ax = plt.subplots(figsize=(3.33, 3.33/1.618))
    
    summary_data = []
    for group in group_names:
        for metric in q_mapping.values():
            group_metric_data = likert_results_df[likert_results_df['group'] == group][metric]
            summary_data.append({
                'Group': group_labels[group],
                'Metric': q_labels[metric],
                'Mean': group_metric_data.mean(),
                'SE': group_metric_data.std() / np.sqrt(len(group_metric_data))
            })
    summary_df = pd.DataFrame(summary_data)
    
    sns.barplot(data=summary_df, x='Metric', y='Mean', hue='Group',
                palette=[GROUP_COLORS[g] for g in group_names],
                hue_order=[group_labels[g] for g in group_names],
                saturation=1, ax=ax, errorbar=None)
    
    # Add error bars manually
    x_positions = np.arange(len(q_mapping))
    width = 0.8 / len(group_names)
    for i, group in enumerate(group_names):
        group_summary = summary_df[summary_df['Group'] == group_labels[group]]
        positions = x_positions + (i - 1) * width
        ax.errorbar(positions, group_summary['Mean'], yerr=group_summary['SE'],
                    fmt='none', color='black', capsize=3, alpha=0.7)
    
    ax.set_ylabel('Mean Rating (1-5)')
    ax.set_xlabel('')
    ax.set_ylim(1, 5)
    ax.legend(title='')
    
    
    viz_config.save_fig(os.path.join(plot_dir, 'likert_summary.pdf'))
    plt.close()
    
    # Save results
    results_path = os.path.join(plot_dir, 'rq3_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to: {results_path}")
    
    return all_results


def rq3_explaination_preference(control_df, plain_df, pt_df, plot_dir):
    """Analyze user preferences for explanation types (RQ3)"""
    from scipy.stats import chisquare, chi2_contingency
    control_df = deepcopy(control_df)
    plain_df = deepcopy(plain_df)
    pt_df = deepcopy(pt_df)
    # Version name mapping for display
    version_to_label = {"control": "Control", "v1": "PT", "v2": "Plain"}
    preference_order = ["Control", "Plain", "PT"]
    
    os.makedirs(plot_dir, exist_ok=True)
    
    # Validate total subjects across all groups
    all_subjects = set()
    for df in [control_df, plain_df, pt_df]:
        all_subjects.update(df['subject'].unique())
    total_subjects = len(all_subjects)
    print(f"Total unique subjects: {total_subjects} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects == TOTAL_SUBJECTS, f"Subject count mismatch: {total_subjects} != {TOTAL_SUBJECTS}"
    
    # Extract preference responses for each group
    group_names = ['control', 'plain', 'pt']
    group_labels = {'control': 'Control', 'plain': 'Plain', 'pt': 'PT'}
    all_pref_data = []
    
    total_subjects_after_dedup = 0
    for group_name, df in zip(group_names, [control_df, plain_df, pt_df]):
        pref_df = df[(df['trial_type'] == 'survey-html-form') & (df['trial_index'] == 33)].copy()
        before_dedup = len(pref_df)
        pref_df = pref_df.drop_duplicates(subset=['subject'])
        after_dedup = len(pref_df)
        total_subjects_after_dedup += after_dedup
        print(f"  {group_name}: {before_dedup} -> {after_dedup} preference responses after dedup")
        
        for _, row in pref_df.iterrows():
            response = row['response']
            order = row.get('order')
            if isinstance(response, dict) and 'preferred' in response and isinstance(order, list):
                pref_key = response['preferred']  # 'A', 'B', or 'C'
                # Build letter-to-version mapping from the order column
                letter_to_version = {d['letter']: d['version'] for d in order}
                # Get the actual version for the preferred letter
                preferred_version = letter_to_version.get(pref_key)
                # Map version to display label
                pref_label = version_to_label.get(preferred_version, preferred_version)
                all_pref_data.append({
                    'subject': row['subject'],
                    'group': group_name,
                    'preference_key': pref_key,
                    'preference': pref_label
                })
    
    pref_results_df = pd.DataFrame(all_pref_data)
    
    # Verify total subjects after deduplication
    print(f"\nTotal subjects after dedup: {total_subjects_after_dedup} (expected: {TOTAL_SUBJECTS})")
    assert total_subjects_after_dedup == TOTAL_SUBJECTS, \
        f"Subject count after dedup mismatch: {total_subjects_after_dedup} != {TOTAL_SUBJECTS}"
    
    print(f"Total preference responses: {len(pref_results_df)}")
    print(f"Per group: {pref_results_df.groupby('group').size().to_dict()}")
    
    # Compute overall preference distribution
    print(f"\n{'='*50}")
    print("OVERALL PREFERENCE DISTRIBUTION")
    print(f"{'='*50}")
    
    overall_counts = pref_results_df['preference'].value_counts()
    overall_pcts = pref_results_df['preference'].value_counts(normalize=True) * 100
    
    for pref in preference_order:
        count = overall_counts.get(pref, 0)
        pct = overall_pcts.get(pref, 0)
        print(f"  {pref}: {count} ({pct:.1f}%)")
    
    # Chi-square test for uniform distribution
    observed = [overall_counts.get(pref, 0) for pref in preference_order]
    expected = [len(pref_results_df) / 3] * 3
    chi2_uniform, p_uniform = chisquare(observed, f_exp=expected)
    sig = "*" if p_uniform < 0.05 else ""
    print(f"\nChi-square (vs uniform): χ²={chi2_uniform:.3f}, p={p_uniform:.4f}{sig}")
    
    # Preference distribution by assigned group
    print(f"\n{'='*50}")
    print("PREFERENCE BY ASSIGNED GROUP")
    print(f"{'='*50}")
    
    contingency_data = []
    for group in group_names:
        group_data = pref_results_df[pref_results_df['group'] == group]
        group_counts = group_data['preference'].value_counts()
        row = [group_counts.get(pref, 0) for pref in preference_order]
        contingency_data.append(row)
        
        print(f"\n{group.upper()}:")
        for pref in preference_order:
            count = group_counts.get(pref, 0)
            pct = count / len(group_data) * 100 if len(group_data) > 0 else 0
            print(f"  {pref}: {count} ({pct:.1f}%)")
    
    # Chi-square test for independence (group vs preference)
    contingency_table = np.array(contingency_data)
    chi2_indep, p_indep, dof, expected_freq = chi2_contingency(contingency_table)
    sig = "*" if p_indep < 0.05 else ""
    print(f"\nChi-square (independence): χ²={chi2_indep:.3f}, df={dof}, p={p_indep:.4f}{sig}")
    
    # Prepare results dictionary
    all_results = {
        'overall': {
            'counts': {pref: int(overall_counts.get(pref, 0)) for pref in preference_order},
            'percentages': {pref: float(overall_pcts.get(pref, 0)) for pref in preference_order},
            'chi_square_uniform': {'chi2': chi2_uniform, 'p': p_uniform}
        },
        'by_group': {},
        'chi_square_independence': {'chi2': chi2_indep, 'df': dof, 'p': p_indep}
    }
    
    for group in group_names:
        group_data = pref_results_df[pref_results_df['group'] == group]
        group_counts = group_data['preference'].value_counts()
        group_pcts = group_data['preference'].value_counts(normalize=True) * 100
        all_results['by_group'][group] = {
            'counts': {pref: int(group_counts.get(pref, 0)) for pref in preference_order},
            'percentages': {pref: float(group_pcts.get(pref, 0)) for pref in preference_order},
            'n': len(group_data)
        }
    
    # Plot 1: Overall preference distribution
    fig, ax = plt.subplots()
    
    overall_plot_data = pd.DataFrame({
        'Preference': preference_order,
        'Count': [overall_counts.get(pref, 0) for pref in preference_order]
    })
    sns.barplot(data=overall_plot_data, x='Preference', y='Count',
                palette=[GROUP_COLORS[p.lower()] for p in preference_order],
                order=preference_order, hue='Preference', saturation=1, ax=ax)
    
    # Add count labels on bars
    for container in ax.containers:
        ax.bar_label(container, fontsize=10)
    
    ax.set_ylabel('Count')
    ax.set_xlabel('Preferred Explanation Type')
    ax.set_ylim(0, overall_plot_data['Count'].max() * 1.15)
    if ax.get_legend():
        ax.get_legend().remove()
    
    viz_config.save_fig(os.path.join(plot_dir, 'preference_overall.pdf'))
    plt.close()
    
    # Plot 2: Preference by assigned group
    fig, ax = plt.subplots(figsize=(8, 5))
    
    plot_data = []
    for group in group_names:
        group_data = pref_results_df[pref_results_df['group'] == group]
        group_counts = group_data['preference'].value_counts()
        for pref in preference_order:
            plot_data.append({
                'Assigned Group': group_labels[group],
                'Preference': pref,
                'Count': group_counts.get(pref, 0)
            })
    
    plot_df = pd.DataFrame(plot_data)
    
    sns.barplot(data=plot_df, x='Assigned Group', y='Count', hue='Preference',
                palette=[GROUP_COLORS[p.lower()] for p in preference_order],
                hue_order=preference_order, saturation=1, ax=ax)
    
    ax.set_ylabel('Count')
    ax.set_xlabel('Assigned Group')
    ax.legend(title='Preference')
    
    viz_config.save_fig(os.path.join(plot_dir, 'preference_by_group.pdf'))
    plt.close()
    
    # Plot 3: Percentage stacked bar by group
    fig, ax = plt.subplots(figsize=(8, 5))
    
    stacked_data = []
    for group in group_names:
        group_data = pref_results_df[pref_results_df['group'] == group]
        group_pcts = group_data['preference'].value_counts(normalize=True) * 100
        for pref in preference_order:
            stacked_data.append({
                'Group': group_labels[group],
                'Preference': pref,
                'Percentage': group_pcts.get(pref, 0)
            })
    stacked_df = pd.DataFrame(stacked_data)
    
    stacked_df = stacked_df.pivot(index='Group', columns='Preference', values='Percentage')
    stacked_df = stacked_df[preference_order]
    stacked_df = stacked_df.reindex([group_labels[g] for g in group_names])
    
    stacked_df.plot(kind='bar', stacked=True, ax=ax, width=0.6,
                    color=[GROUP_COLORS[p.lower()] for p in preference_order])
    
    ax.set_ylabel('Percentage (%)')
    ax.set_xlabel('Assigned Group')
    ax.set_xticklabels([group_labels[g] for g in group_names], rotation=0)
    ax.legend(title='Preference')
    ax.set_ylim(0, 100)
    
    viz_config.save_fig(os.path.join(plot_dir, 'preference_by_group_pct.pdf'))
    plt.close()
    
    # Save results
    results_path = os.path.join(plot_dir, 'RQ3_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to: {results_path}")
    
    return all_results



def print_demographics(demographic_dict):
    """Print demographic distribution (age, gender, education, english fluency, race)."""
    education_order = ['highschool', 'college', 'bachelor', 'graduate']
    education_labels = {'bachelor': 'Bachelor', 'highschool': 'High School', 'college': 'College', 'graduate': 'Graduate'}
    
    demographics = []
    for subject, response in demographic_dict.items():
        if isinstance(response, dict):
            demographics.append({
                'subject': subject,
                'age': int(response.get('age', 0)),
                'gender': response.get('gender', 'unknown').lower(),
                'education': response.get('education', 'unknown').lower(),
                'english_fluency': int(response.get('english_fluency', 0)),
                'race': response.get('race', 'unknown').lower()
            })
    
    demo_df = pd.DataFrame(demographics)
    
    print(f"\n{'='*50}")
    print("DEMOGRAPHIC SUMMARY")
    print(f"{'='*50}")
    print(f"Total subjects: {len(demo_df)}")
    
    print(f"\nAge: mean={demo_df['age'].mean():.1f}, std={demo_df['age'].std():.1f}")
    print(f"  Range: {demo_df['age'].min()}-{demo_df['age'].max()}")
    age_bins = [18, 25, 35, 45, 55, 65, 100]
    age_labels = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    demo_df['age_group'] = pd.cut(demo_df['age'], bins=age_bins, labels=age_labels, right=False)
    for label in age_labels:
        count = (demo_df['age_group'] == label).sum()
        pct = count / len(demo_df) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")
    
    print(f"\nGender:")
    for gender, count in demo_df['gender'].value_counts().items():
        pct = count / len(demo_df) * 100
        print(f"  {gender}: {count} ({pct:.1f}%)")
    
    print(f"\nEducation:")
    edu_counts = demo_df['education'].value_counts()
    for edu in education_order:
        if edu in edu_counts.index:
            count = edu_counts[edu]
            pct = count / len(demo_df) * 100
            print(f"  {education_labels.get(edu, edu)}: {count} ({pct:.1f}%)")
    
    print(f"\nEnglish Fluency (1-5):")
    for fluency, count in demo_df['english_fluency'].value_counts().sort_index().items():
        pct = count / len(demo_df) * 100
        print(f"  {fluency}: {count} ({pct:.1f}%)")
    
    print(f"\nRace:")
    for race, count in demo_df['race'].value_counts().items():
        pct = count / len(demo_df) * 100
        print(f"  {race}: {count} ({pct:.1f}%)")


def main():
    plain_df = load_group_data('plainv2')
    control_df = load_group_data('control')
    pt_df = load_group_data('ptv1')

    plain_df = plain_df[~plain_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    control_df = control_df[~control_df['subject'].isin(INCOMPLETE_SUBJECTS)]
    pt_df = pt_df[~pt_df['subject'].isin(INCOMPLETE_SUBJECTS)]

    # trial index 34, survey-html-form
    demographic_dict = {}
    for df in [control_df, plain_df, pt_df]:
        for subject in df['subject'].unique():
            subject_data = df[df['subject'] == subject]
            demographic_response = subject_data[subject_data['trial_index'] == 34]['response']
            if not demographic_response.empty:
                demographic_dict[subject] = demographic_response.iloc[0]

    print("="*100)
    print("Demographics")
    print("="*100)
    print_demographics(demographic_dict)
    print("="*100)
    print("RQ1 Accuracy")
    print("="*100)
    rq1_accuracy(control_df, plain_df, pt_df, demographic_dict, "user_study/results/rq1/")
    print("="*100)
    print("Modeling Pre-Train vs Post-Train Accuracy")
    print("="*100)
    modeling_pre_train_acc(control_df, plain_df, pt_df, "user_study/results/modeling_pre_train_acc/")
    print("="*100)
    print("RQ3 Usefulness and Trust")
    print("="*100)
    rq3_usefullness_and_trust(control_df, plain_df, pt_df, "user_study/results/rq3/")
    print("="*100)
    print("RQ3 Explanation Preference")
    print("="*100)
    rq3_explaination_preference(control_df, plain_df, pt_df, "user_study/results/rq3/")


if __name__ == "__main__":
    main()