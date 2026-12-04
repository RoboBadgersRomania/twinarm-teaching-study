"""S7: the figures' shared style (IEEE two-column A4, Times-like text at 8 pt) and where they are written.

Colors: the two conditions (and, in the system figures, MPC on and off) take a blue/orange pair checked for color-
vision deficiency (CVD Delta E 24.7 on white, all checks of the dataviz validator pass); each also has its own marker
shape, so the figures read in grayscale print. Text stays in the ink colors, never in a series color.

Real figures go to paper/figs/. Figures drawn from synthetic data go to data/synthetic/figs/, are named SYNTHETIC_...,
carry a diagonal "SYNTHETIC DATA" mark and the word SYNTHETIC in their PDF metadata; check_paper.py refuses them.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

COLUMN_IN = 3.5      # IEEE column width
TEXT_IN = 7.16       # IEEE text width (two columns)

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"      # primary text
INK2 = "#52514e"     # secondary text
MUTED = "#898781"    # annotations, per-participant lines
GRID = "#e1e0d9"     # hairline grid
AXIS = "#c3c2b7"     # axis lines

# condition -> (label, color, marker); master first because it is the system the paper is about
COND = {"M": ("Master arm", BLUE, "o"), "J": ("Keyboard jog", ORANGE, "s")}
MPC = {"on": ("MPC on", BLUE, "o"), "off": ("MPC off", ORANGE, "^")}


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "pdf.fonttype": 42,          # TrueType fonts, embedded (IEEE PDF eXpress refuses Type 3)
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })


def folders(synthetic):
    """Where the inputs are and where the figure goes, for real or synthetic data."""
    d = common.default_dirs(synthetic)
    figs = os.path.join(common.ROOT, "data", "synthetic", "figs") if synthetic else \
        os.path.join(common.ROOT, "paper", "figs")
    return d["study"], d["system"], d["results"], figs


def save(fig, name, synthetic, script, figs=None):
    """Write the figure as PDF with fixed metadata (a rebuild gives the same file) and no author."""
    figs = figs or folders(synthetic)[3]
    os.makedirs(figs, exist_ok=True)
    meta = {"CreationDate": None, "ModDate": None, "Creator": "scripts/" + script, "Producer": None,
            "Author": None, "Title": None}
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC DATA", ha="center", va="center", rotation=20, fontsize=26, color="#d0cfc8",
                 alpha=0.6, zorder=100, transform=fig.transFigure)
        meta["Subject"] = "SYNTHETIC test figure, not results"
    path = common.out_path(figs, name, synthetic)
    fig.savefig(path, metadata=meta)
    plt.close(fig)
    print("wrote", path)
    return path


def panel(ax, letter, title):
    ax.set_title("(%s) %s" % (letter, title), loc="left", pad=4)
