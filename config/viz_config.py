import functools
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import seaborn as sns


LATEX_SCAMBRIDGE = r"\textsc{ScamBridge}"


def format_brand_label(label):
    """Render the project name with the same small-caps styling as LaTeX."""
    if LATEX_SCAMBRIDGE in label:
        return label
    return re.sub(
        r"(?<![A-Za-z])(?:SPADE|ScamBridge)(?![A-Za-z])",
        lambda _match: LATEX_SCAMBRIDGE,
        label,
    )


@functools.cache
def _latex_small_caps_available():
    """True when a TeX install with the newtx fonts can render the small caps."""
    kpsewhich = shutil.which("kpsewhich")
    if not (shutil.which("latex") and kpsewhich):
        return False
    found = subprocess.run([kpsewhich, "ntx-Regular-tlf-ot1.tfm"], capture_output=True, text=True)
    return bool(found.stdout.strip())


def style_brand_texts(texts):
    """Use LaTeX only for labels containing the small-caps project name.

    Without a TeX install with newtx, the name is drawn in the regular font instead.
    """
    for text in texts:
        if LATEX_SCAMBRIDGE in text.get_text():
            if _latex_small_caps_available():
                text.set_usetex(True)
            else:
                text.set_text(text.get_text().replace(LATEX_SCAMBRIDGE, "ScamBridge"))


# URW Nimbus Roman is metrically compatible with Times New Roman. Registering it
# keeps figures in the paper font on machines where Times New Roman is absent;
# where Times New Roman is installed the list below prefers it.
_NIMBUS_DIR = Path("/usr/share/fonts/opentype/urw-base35")
_NIMBUS_FILES = (
    "NimbusRoman-Regular.otf",
    "NimbusRoman-Bold.otf",
    "NimbusRoman-Italic.otf",
    "NimbusRoman-BoldItalic.otf",
)


def _serif_stack():
    stack = ['Times New Roman', 'Times', 'DejaVu Serif', 'serif']
    if all((_NIMBUS_DIR / name).exists() for name in _NIMBUS_FILES):
        for name in _NIMBUS_FILES:
            fm.fontManager.addfont(_NIMBUS_DIR / name)
        stack.insert(2, 'Nimbus Roman')
    return stack


def set_paper_style(use_latex=False, constrained_layout=True):
    """
    Sets the plot style to match USENIX two-column 10pt papers.
    Call this function at the top of your scripts.

    Pass constrained_layout=False in scripts that place axes themselves with
    tight_layout() or subplots_adjust(); matplotlib ignores those calls while
    constrained layout is active.
    """
    sns.set_theme(style="whitegrid", context="paper")

    # USENIX column width is approx 3.33 inches.
    width_inch = 3.3
    height_inch = width_inch / 1.618

    params = {
        # --- LaTeX & Font Integration ---
        'text.usetex': use_latex,
        'text.latex.preamble': r'\usepackage{newtxtext,newtxmath}',
        'font.family': 'serif',         # Match paper font
        'font.serif': _serif_stack(),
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
        'figure.constrained_layout.use': constrained_layout,
        # --- Line Styles ---
        'lines.linewidth': 1.5,         # Thicker lines for visibility
        'lines.markersize': 4,
        'grid.alpha': 0.3,              # Light grid lines

        # --- Camera-ready output ---
        'pdf.fonttype': 42,             # embed TrueType, not Type-3
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
    }

    sns.set_palette("colorblind")

    plt.rcParams.update(params)


def save_fig(filename, fig=None, **kwargs):
    """
    Standardized saving helper.

    Format is taken from the file extension (PDF when there is none), so the
    same helper serves vector figures and the raster copies some scripts also
    emit. Pass fig to save a specific figure rather than the current one, which
    matters when a script keeps several figures open. Extra keyword arguments
    are passed through to savefig.
    """
    suffix = Path(filename).suffix.lstrip('.').lower()
    opts = {
        'format': suffix or 'pdf',
        'bbox_inches': 'tight',
        'pad_inches': 0.02,
    }
    opts.update(kwargs)

    (fig or plt).savefig(filename, **opts)
    print(f"Saved figure: {filename}")
