"""Shared matplotlib style for QNIR paper figures.
"""

import shutil
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colormaps
SEQUENTIAL_CMAP = "viridis"   # ordered quantities: noise sweeps, MSE, R2
DIVERGING_CMAP = "RdBu_r"     # signed quantities: operators, correlations

# Colorblind safe qualitative palette (Okabe Ito) for discrete series
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

# Figure sizes in inches
FIGSIZE_SINGLE = (5.0, 3.6)   # one panel
FIGSIZE_WIDE = (10.0, 3.8)    # two panels side by side
FIGSIZE_GRID = (10.0, 7.0)    # multi panel grid

def _latex_available():
    """Return True when the local TeX install is complete enough for matplotlib."""
    if os.environ.get("QNIR_USE_TEX") != "1":
        return False

    if shutil.which("latex") is None or shutil.which("dvipng") is None:
        return False

    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return False

    import subprocess

    return (
        subprocess.run(
            [kpsewhich, "cmr17.tfm"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


_RC = {
    "text.usetex": _latex_available(),
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "legend.title_fontsize": 10,
    "figure.titlesize": 13,
    "figure.figsize": FIGSIZE_SINGLE,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
    "axes.linewidth": 0.8,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "0.7",
    "legend.fancybox": False,
}


def apply_paper_style():
    """Apply the QNIR paper style to all subsequent matplotlib figures."""
    _RC["text.usetex"] = _latex_available()
    mpl.rcParams.update(_RC)
    if not _RC["text.usetex"]:
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            for text in fig.findobj(match=mpl.text.Text):
                text.set_usetex(False)


def panel_label(ax, letter):
    """Tag a subplot with a bold (letter) panel label at the top left."""
    ax.set_title(f"({letter})", loc="left", fontweight="bold")


def noise_colors(n):
    """Return n evenly spaced colors from the sequential colormap."""
    cmap = mpl.colormaps[SEQUENTIAL_CMAP]
    return [cmap(i / max(n - 1, 1)) for i in range(n)]
