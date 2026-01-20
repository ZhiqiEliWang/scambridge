import matplotlib.pyplot as plt
import seaborn as sns

def set_paper_style(use_latex=False):
    """
    Sets the plot style to match USENIX two-column 10pt papers.
    Call this function at the top of your scripts.
    """
    sns.set_theme(style="whitegrid", context="paper")

    # 2. USENIX Specific Dimensions
    # USENIX column width is approx 3.33 inches.
    width_inch = 3.3
    height_inch = width_inch / 1.618

    params = {
        # --- LaTeX & Font Integration ---
        'text.usetex': use_latex,
        'font.family': 'serif',         # Match paper font
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif', 'serif'], 
        'mathtext.fontset': 'stix',
        
        # --- Font Sizes (Matches 10pt paper) ---
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,           
        'ytick.labelsize': 8,
        'legend.fontsize': 8,

        # --- Figure Layout ---
        'figure.figsize': [width_inch, height_inch],
        'figure.constrained_layout.use': True,
        # --- Line Styles ---
        'lines.linewidth': 1.5,         # Thicker lines for visibility
        'lines.markersize': 4,
        'grid.alpha': 0.3,              # Light grid lines
    }

    sns.set_palette("colorblind")
    
    
    plt.rcParams.update(params)

def save_fig(filename):
    """
    Standardized saving helper. 
    Ensures vector format (PDF) and removes whitespace.
    """
        
    plt.savefig(
        filename, 
        format='pdf', 
        bbox_inches='tight', 
        pad_inches=0.02,     
    )
    print(f"Saved figure: {filename}")