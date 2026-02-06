import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from config.viz_config import save_fig, set_paper_style
set_paper_style()

# Data from PsyScam results - GPT family + Gemini-2.5-pro + Claude Haiku
data = {
    'Model': [
        'GPT-5.1\n(R)', 'GPT-5.1\n(R)',
        'GPT-5.1\n(NR)', 'GPT-5.1\n(NR)',
        'GPT-5\n-mini(R)', 'GPT-5\n-mini(R)',
        'Gemini-2.5\n-pro (R)', 'Gemini-2.5\n-pro (R)',
        'Haiku-4.5\n(R)', 'Haiku-4.5\n(R)',
    ],
    'Prompting': [
        'Without PT', 'With PT',
        'Without PT', 'With PT',
        'Without PT', 'With PT',
        'Without PT', 'With PT',
        'Without PT', 'With PT',
    ],
    'F1': [
        0.9223, 0.9275,  # GPT-5.1 reasoning
        0.8381, 0.8937,  # GPT-5.1 no reasoning
        0.8345, 0.9112,  # GPT-5-mini reasoning
        0.8697, 0.9084,  # Gemini-2.5-pro reasoning
        0.7569, 0.7765,  # Haiku reasoning
    ]
}

df = pd.DataFrame(data)

# Create the plot
fig, ax = plt.subplots()

# Create grouped bar chart
bar_plot = sns.barplot(
    data=df, 
    x='Model', 
    y='F1', 
    hue='Prompting',
    ax=ax,
    saturation=1,
    palette="colorblind",
)

# Customize
ax.set_ylabel('F1 Score')
ax.set_xlabel('')
ax.set_ylim(0.6, 1.0)

# Add value labels on bars
for container in ax.containers:
    ax.bar_label(container, fmt=lambda x: f'{x:.2f}'.lstrip('0'), padding=1)

# Legend - move to lower right to avoid overlap with bars
ax.legend(title='', loc='lower right', framealpha=0.9)

# Adjust layout to prevent label overlap
plt.tight_layout()

# sns.despine()

# Save figure
save_fig('proprietory_model_perf.pdf')

plt.show()