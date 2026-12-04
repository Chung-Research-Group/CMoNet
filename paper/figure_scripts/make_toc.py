"""TOC graphic (3.25 x 1.75 in, vector): MOF structure -> CMoNet -> hydrophobic / hydrophilic class,\nshown as schematic water isotherms (the class follows where the isotherm rises).
Reuses the drawing helpers of make_scheme.py. Run from figbuild/:  python3 -I scripts/make_toc.py
"""
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts")
import make_scheme as ms  # noqa: E402

W, H = 3.25, 1.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
ms.ax = ax
PHILIC, PHOBIC = "#2F6DB5", "#E0942F"


def isotherm_panel(x0, y0, w, h):
    """Schematic water isotherms (uptake vs P/P0). Hydrophilic: uptake rises at low P/P0 (large K_H);
    hydrophobic: little uptake until a late step. Coordinates in inches, y increases downward."""
    X = lambda u: x0 + u * w
    Y = lambda v: y0 + h - v * h
    ax.plot([X(0), X(0), X(1.0)], [Y(1.0), Y(0), Y(0)], color="#222222", lw=0.8,
            solid_joinstyle="miter", zorder=2)
    u = np.linspace(0, 1, 300)
    K = 40.0
    philic = 0.80 * (1 + K) * u / (1 + K * u)
    sig = lambda z: 1 / (1 + np.exp(-z))
    u0, s0 = 0.74, 0.035
    phobic = 0.80 * (sig((u - u0) / s0) - sig(-u0 / s0)) / (sig((1 - u0) / s0) - sig(-u0 / s0))
    ax.plot(X(u), Y(philic), color=PHILIC, lw=1.5, zorder=3, solid_capstyle="round")
    ax.plot(X(u), Y(phobic), color=PHOBIC, lw=1.5, zorder=3, solid_capstyle="round")
    ms.T(X(0.12), Y(0.97), "Hydrophilic", size=7, ha="left")
    ms.T(X(0.07), Y(0.20), "Hydrophobic", size=7, ha="left")
    ms.T(X(0), Y(0) + 0.08, "0", size=6.5)
    ms.T(X(1), Y(0) + 0.08, "1", size=6.5)
    ms.T(X(0.5), Y(0) + 0.10, "$P/P_0$", size=7)
    ms.T(X(0) - 0.07, Y(0.5), "H$_2$O uptake", size=6.5, rotation=90)


# left: MOF
ms.irmof(0.44, 0.86, 0.74)
ms.T(0.44, 0.16, "MOF", size=8, bold=True)
ms.arr(0.85, 0.86, 1.01, 0.86, lw=0.9)

# middle: CMoNet classifier
ms.box(1.03, 0.30, 0.90, 1.12, ms.COL["pool"], ms.COL["poolF"], lw=0.9, r=0.06)
ms.T(1.48, 0.44, "CMoNet", size=8.5, bold=True)
ms.graph_icon(1.24, 0.82, 0.60)
ms.T(1.52, 0.82, "+", size=8)
ms.cube(1.61, 0.71, 0.20)
ms.T(1.48, 1.16, "charged graph\n+ electrostatic grid", size=7, linespacing=1.1)
ms.arr(1.93, 0.86, 2.07, 0.86, lw=0.9)

# right: classification, defined by where the water isotherm rises
ms.T(2.70, 0.16, "Classified as", size=8, bold=True)
isotherm_panel(2.22, 0.36, 0.95, 0.84)
ms.T(1.625, 1.60, "ROC-AUC 0.85, group-based 5-fold cross-validation", size=7)

fig.savefig("figures/TOC.pdf")
fig.savefig("figures/TOC.png", dpi=400)
print("written")
