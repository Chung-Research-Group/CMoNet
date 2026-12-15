"""TOC graphic (3.25 x 1.75 in, vector): MOF structure -> CMoNet -> hydrophobic / hydrophilic class, shown
as schematic water isotherms (the class follows where the isotherm rises; no contact-angle droplets).
Reuses the renderers of make_scheme.py and cmonet_art.py. Text: 8.5 pt (titles), 7 pt (labels).
Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/make_toc.py [OUTDIR]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_scheme as ms  # noqa: E402
import cmonet_art as art  # noqa: E402

W, H = 3.25, 1.75
PHILIC, PHOBIC = "#2F6DB5", "#E0942F"
F_T, F_L = 8.5, 7
BG = "#F4F6F9"


def panel_bg(x, y, w, h, fc=BG, ec="none", lw=0.0, r=0.06):
    """Rounded background of a panel."""
    ms.ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec,
                                   lw=lw, zorder=0.5))


def isotherm_panel(x0, y0, w, h):
    """Schematic water isotherms (uptake vs P/P0). Hydrophilic: uptake rises at low P/P0 (large K_H);
    hydrophobic: little uptake until a late step. Coordinates in inches, y increases downward."""
    ax = ms.ax
    X = lambda u: x0 + u * w
    Y = lambda v: y0 + h - v * h
    u = np.linspace(0, 1, 300)
    K = 30.0
    philic = 0.82 * (1 + K) * u / (1 + K * u)
    sig = lambda z: 1 / (1 + np.exp(-z))
    u0, s0 = 0.875, 0.025
    phobic = 0.82 * (sig((u - u0) / s0) - sig(-u0 / s0)) / (sig((1 - u0) / s0) - sig(-u0 / s0))
    ax.fill_between(X(u), Y(0), Y(philic), color=PHILIC, alpha=0.10, lw=0, zorder=1.5)
    ax.fill_between(X(u), Y(0), Y(phobic), color=PHOBIC, alpha=0.14, lw=0, zorder=1.6)
    ax.plot(X(u), Y(philic), color=PHILIC, lw=1.6, zorder=3, solid_capstyle="round")
    ax.plot(X(u), Y(phobic), color=PHOBIC, lw=1.6, zorder=3, solid_capstyle="round")
    ax.annotate("", xy=(X(1.05), Y(0)), xytext=(X(0), Y(0)), zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.8, color="#222222",
                                shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(X(0), Y(1.08)), xytext=(X(0), Y(0)), zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.8, color="#222222",
                                shrinkA=0, shrinkB=0))
    ms.T(X(0.10), Y(0.97), "Hydrophilic", size=F_L, ha="left", color=PHILIC, bold=True)
    ms.T(X(0.035), Y(0.11), "Hydrophobic", size=F_L, ha="left", color="#B86E10", bold=True)
    ms.T(X(0.5), Y(0) + 0.11, "$P/P_0$", size=F_L)
    ms.T(X(0) - 0.08, Y(0.5), "H$_2$O uptake", size=F_L, rotation=90)


def draw():
    """Draw the TOC graphic."""
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ms.fig, ms.ax, ms.W, ms.H = fig, ax, W, H
    # left: MOF
    panel_bg(0.03, 0.05, 1.04, 1.40)
    ms.T(0.55, 0.17, "MOF", size=F_T, bold=True)
    ms.irmof(0.55, 0.80, 0.96)
    ms.arr(1.08, 0.82, 1.20, 0.82, lw=1.0, ms=7)
    # middle: CMoNet with its two charge-derived inputs
    panel_bg(1.21, 0.05, 0.92, 1.40, fc=ms.COL["poolF"], ec=ms.COL["pool"], lw=0.9)
    ms.T(1.67, 0.17, "CMoNet", size=F_T, bold=True, color="#4B3780")
    a, hg, _ = ms.frag_box(1.31, 0.36, 0.72, pad=0.45)
    xy, S, q, bonds, dang, _ = ms.FRAG
    art.charged_graph(a, xy, S, q, bonds, dang, node_scale=1.05, edge_lw=0.6, pad=0.45, dang_on=False)
    ms.T(1.67, 0.36 + hg + 0.09, "charged graph", size=F_L)
    ms.T(1.67, 0.36 + hg + 0.25, "+", size=F_T, bold=True)
    ms.cube(1.55, 0.98, 0.22)
    ms.T(1.67, 1.32, "electrostatic grid", size=F_L)
    ms.arr(2.14, 0.82, 2.26, 0.82, lw=1.0, ms=7)
    # right: class, defined by where the water isotherm rises
    panel_bg(2.27, 0.05, 0.95, 1.40)
    ms.T(2.745, 0.17, "Classified as", size=F_T, bold=True)
    isotherm_panel(2.38, 0.36, 0.79, 0.80)
    ms.T(1.625, 1.62, "ROC-AUC 0.88, group-based 5-fold cross-validation", size=F_L)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig = draw()
    fig.savefig(out / "TOC.pdf")
    fig.savefig(out / "TOC.png", dpi=300)
    print("written", out / "TOC.pdf")
