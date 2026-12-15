"""Shared style for the CMoNet manuscript figures (JCIM, 6.5 in text width)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

_LIB = "/usr/share/fonts/truetype/liberation/"
for _f in ("Regular", "Bold", "Italic", "BoldItalic"):
    fm.fontManager.addfont(f"{_LIB}LiberationSans-{_f}.ttf")

mpl.rcParams.update({
    "font.family": "Liberation Sans",          # metric-compatible with Arial
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.edgecolor": "#333333",
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "#333333",
    "legend.framealpha": 1.0,
    "legend.borderpad": 0.4,
    "patch.linewidth": 0.6,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
})

# colors (validated with the dataviz palette checker for CVD separation)
PHOBIC = "#E0942F"      # hydrophobic class (amber)
PHILIC = "#2F6DB5"      # hydrophilic class (blue)
CMONET = "#6A51A3"      # CMoNet and its variants (accent)
BASE = "#8C8C8C"        # benchmark models / other variants
DOT = "#B5B5B5"         # per-split points
GROUP = "#3B5B7E"       # group-based split
UNGROUP = "#D95F02"     # ungrouped split
MIXED = "#C2452D"       # groups containing both labels
INK = "#222222"
MUTED = "#222222"
GRID = "#E6E6E6"

W2 = 6.5   # double-column figure width used in the manuscript (in)


def panel_letters(fig, axes, letters=None, dx=0.0, dy=0.0, size=10):
    """Bold panel letters at the top-left of each axes' tight bounding box."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    letters = letters or "abcdefghij"
    for ax, ch in zip(axes, letters):
        tb = ax.get_tightbbox(r)
        x0, _ = inv.transform((tb.x0, 0))
        _, y1 = inv.transform((0, tb.y1))
        fig.text(x0 + dx, y1 + dy, ch, ha="left", va="bottom", fontsize=size,
                 fontweight="bold", color=INK)


def axes_in(fig, x, y, w, h, **kw):
    """Add axes with position given in inches from the bottom-left corner."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter_at(fig, x, y, ch, size=10):
    """Panel letter at (x, y) in inches from the bottom-left corner (top-left anchor)."""
    W, H = fig.get_size_inches()
    fig.text(x / W, y / H, ch, ha="left", va="top", fontsize=size, fontweight="bold", color=INK)


def save(fig, name, outdir="figures"):
    """Save a figure as PDF and PNG (300 dpi) and close it."""
    fig.savefig(f"{outdir}/{name}.pdf")
    fig.savefig(f"{outdir}/{name}.png", dpi=300)
    plt.close(fig)
