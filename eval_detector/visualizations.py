from typing import List, Dict, Any, Tuple
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config.viz_config as viz_config
viz_config.set_paper_style(constrained_layout=False)

SCAMBRIDGE_SETUP = 'ScamBridge (Ours)'

plt.rcParams.update({
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 6,
    'legend.title_fontsize': 7,
    'lines.markersize': 6,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.0
})


MODEL_TYPE_ORDER = [
    'gpt-oss-120b',
    'Zero-Shot',
    'Helpful Assistant',
    SCAMBRIDGE_SETUP,
]

base_markers = {
    'gpt-oss:120b': '*',
    'qwen3:0.6b': 'o',
    'qwen3:1.7b': 'p',
    'deepseek-r1:1.5b': '^',
    'gemma3:1b': 'X',
    'llama3.2:1b': 'D',
}

base_model_display_names = {
    'gpt-oss:120b': 'gpt-oss-120b',
    'qwen3:0.6b': 'Qwen3 0.6B',
    'qwen3:1.7b': 'Qwen3 1.7B',
    'deepseek-r1:1.5b': 'DeepSeek-R1 1.5B',
    'gemma3:1b': 'Gemma3 1B',
    'llama3.2:1b': 'Llama3.2 1B',
}

def parse_experiment_name(name: str) -> Tuple[str, str]:
    """Return the plot setup and base model for a configured run."""
    prefix, _, suffix = name.partition('(')
    if ')' not in suffix:
        return 'Other', 'unknown'
    base_model = suffix.split(')', 1)[0].strip()
    prefix = prefix.strip().lower()

    if 'teacher' in prefix:
        model_type = 'gpt-oss-120b'
    elif 'vanilla' in prefix:
        model_type = 'Zero-Shot'
    elif 'helpful-assistant' in prefix or 'helpful' in prefix:
        model_type = 'Helpful Assistant'
    elif 'b4-fine-tuning' in prefix or 'before' in prefix:
        model_type = 'Before Fine-tuning'
    elif 'after-fine-tuning-ood' in prefix or 'ood' in prefix:
        model_type = 'After Fine-tuning (OOD)'
    elif 'after-fine-tuning-id' in prefix or ('after' in prefix and 'id' in prefix):
        model_type = SCAMBRIDGE_SETUP
    else:
        model_type = 'Other'

    return model_type, base_model


def precision_recall_plane(all_model_summaries: List[Dict[str, Any]], output_dir: str, skip_types: List[str] = None) -> None:
    """Single-column precision-recall plot of all models, skipping the model types in skip_types."""
    if skip_types is None:
        skip_types = []

    rows = []
    for summary in all_model_summaries:
        name = summary['name']
        metrics = summary['metrics']

        # The no-filter run is an ablation, not a main setup/base-model result.
        if 'no-filter' in name.lower():
            continue

        model_type, base_model = parse_experiment_name(name)

        if model_type == 'Other' or model_type in skip_types:
            continue

        rows.append({
            'Model': name,
            'Model Type': model_type,
            'Base Model': base_model,
            'Precision': metrics['precision'],
            'Recall': metrics['recall']
        })

    if not rows:
        print("No model data to plot.")
        return

    unique_model_types = sorted(
        set(row['Model Type'] for row in rows),
        key=lambda x: MODEL_TYPE_ORDER.index(x) if x in MODEL_TYPE_ORDER else len(MODEL_TYPE_ORDER)
    )
    palette_colors = sns.color_palette("Set2", n_colors=len(unique_model_types))
    type_colors = {model_type: palette_colors[i] for i, model_type in enumerate(unique_model_types)}

    fig, ax = plt.subplots(figsize=(3.3, 3.0))

    used_model_types = set()
    used_base_models = set()

    for row in rows:
        model_type = row['Model Type']
        base_model = row['Base Model']

        used_model_types.add(model_type)
        used_base_models.add(base_model)

        color = type_colors.get(model_type, 'tab:gray')
        marker = base_markers.get(base_model, 'o')

        ax.scatter(
            row['Recall'],
            row['Precision'],
            color=color,
            marker=marker,
            s=100,
            edgecolors='black',
            linewidths=0.5,
            alpha=0.85,
            zorder=3
        )

    ax.plot([0, 1], [0, 1], '-', color='gray', alpha=0.2, linewidth=0.6, zorder=1)
    ax.annotate('P=R', xy=(0.22, 0.25),
                color='gray', alpha=0.5, fontsize=6,
                rotation=45, va='bottom', ha='center')

    recall_grid = np.linspace(0.01, 1, 100)
    for f1 in [0.3, 0.5, 0.7, 0.8, 0.9]:
        # At precision 1, recall is F1 / (2 - F1). Smaller recalls are infeasible.
        recall = recall_grid[recall_grid >= f1 / (2 - f1)]
        precision = f1 * recall / (2 * recall - f1)
        ax.plot(recall, precision, '--', color='gray', alpha=0.4, linewidth=0.8)

        target_precision = 0.70 if f1 == 0.3 else 0.95
        label_idx = np.argmin(np.abs(precision - target_precision))
        ax.annotate(f'F1={f1}', (recall[label_idx], precision[label_idx]),
                    color='gray', alpha=0.7, fontsize=6)

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, linestyle=':')

    type_handles = []
    type_labels = []
    # Use square patches for Setup legend to avoid confusion with base model markers
    from matplotlib.patches import Patch
    for type_name, color in type_colors.items():
        if type_name in used_model_types:
            type_handles.append(Patch(facecolor=color, edgecolor='none'))
            type_labels.append(viz_config.format_brand_label(type_name))

    base_handles = []
    base_labels = []
    for base_name, marker in base_markers.items():
        if base_name in used_base_models:
            base_handles.append(plt.Line2D([0], [0], marker=marker, color='w',
                               markerfacecolor='gray', markersize=6,
                               markeredgecolor='black', linewidth=0))
            display_name = base_model_display_names.get(base_name, base_name)
            base_labels.append(display_name)

    if type_handles:
        legend1 = ax.legend(type_handles, type_labels,
                          loc='lower left',
                          title='Setup',
                          handlelength=1.0,
                          labelspacing=0.3,
                          borderpad=0.4,
                          framealpha=0.9)
        viz_config.style_brand_texts(legend1.get_texts())
        ax.add_artist(legend1)

    if base_handles:
        ax.legend(base_handles, base_labels,
                 loc='lower right',
                 title='Base Model',
                 handlelength=1.0,
                 labelspacing=0.3,
                 borderpad=0.4,
                 framealpha=0.9)

    fig.tight_layout(pad=0.5)

    output_path = os.path.join(output_dir, 'precision_recall_plane.pdf')
    fig.savefig(output_path, format='pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Plot saved to: {output_path}")
