"""Scheme 1 of the CMoNet manuscript as a vector figure (PDF), drawn with matplotlib.

Assets: data/irmof1/irmof1_grid.npz (IRMOF-1 CoRE CIF with PACMAN charges and its standardized Ewald grid).
Coordinates are in inches from the top-left corner of a 6.5 x 5.0 in canvas.
Run from figbuild/:  python3 -I scripts/make_scheme.py
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch

sys.path.insert(0, "scripts")
from figstyle import INK  # noqa: E402  (also sets fonts)

W, H = 6.5, 5.0
COL = dict(graph="#1B7F79", graphF="#E7F3F2", grid="#2F6DB5", gridF="#E9F0F9", vol="#5F6B7A", volF="#EEF0F3",
           pool="#6A51A3", poolF="#F0EBF7", fuse="#2F3E4E", fuseF="#ECEFF3", line="#3A3A3A")
G = np.load("data/irmof1/irmof1_grid.npz")
Z = np.clip(((G["phi"] - G["phi"].mean()) / G["phi"].std()).reshape(30, 30, 30), -3, 3)
CMAP, NORM = plt.colormaps["RdBu_r"], colors.Normalize(-3, 3)

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def T(x, y, s, size=7, ha="center", va="center", bold=False, color=INK, **kw):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, fontweight="bold" if bold else "normal", color=color, **kw)


def box(x, y, w, h, ec, fc, lw=0.8, ls="-", r=0.05):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", ec=ec, fc=fc,
                                lw=lw, ls=ls, zorder=2))


def block(x, y, w, h, s, ec, fc, size=7, **kw):
    box(x, y, w, h, ec, fc, **kw)
    T(x + w / 2, y + h / 2, s, size=size, linespacing=1.15, zorder=3)


def arr(x1, y1, x2, y2, color=None, lw=0.8, ls="-", head=True):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if head else "-", mutation_scale=6,
                                 lw=lw, color=color or COL["line"], ls=ls, shrinkA=0, shrinkB=0, zorder=4))


def vec(x, y, n, color, w=0.075, h=0.058, colors_=None):
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * h), w, h, fc=(colors_[i] if colors_ else color), ec="white", lw=0.4,
                               zorder=3))


def tokens(x, y, size, weights=None):
    g = size / 6
    P = Z.reshape(6, 5, 6, 5, 6, 5).mean(axis=(1, 3, 5))[:, :, -1]
    for r in range(6):
        for c in range(6):
            fc = CMAP(NORM(np.clip(P[r, c] * 3, -3, 3))) if weights is None else plt.colormaps["Purples"](weights[r, c])
            ax.add_patch(Rectangle((x + c * g, y + r * g), g * 0.88, g * 0.88, fc=fc, ec="#7F8C9A", lw=0.25, zorder=3))


def cube(x, y, s, d=0.42):
    """Vector oblique view of the standardized potential on three faces of the IRMOF-1 grid."""
    n = 30
    polys, cols = [], []
    dx, dy = d * s * 0.62, -d * s * 0.5
    for i in range(n):
        for j in range(n):
            u0, u1, v0, v1 = i / n * s, (i + 1) / n * s, j / n * s, (j + 1) / n * s
            polys.append([(x + u0, y + s - v0), (x + u1, y + s - v0), (x + u1, y + s - v1), (x + u0, y + s - v1)])
            cols.append(Z[i, 0, j])                                             # front face
            a0, a1 = j / n, (j + 1) / n
            polys.append([(x + u0 + a0 * dx, y + a0 * dy), (x + u1 + a0 * dx, y + a0 * dy),
                          (x + u1 + a1 * dx, y + a1 * dy), (x + u0 + a1 * dx, y + a1 * dy)])
            cols.append(Z[i, j, -1])                                            # top face
            polys.append([(x + s + a0 * dx, y + s - v0 + a0 * dy), (x + s + a1 * dx, y + s - v0 + a1 * dy),
                          (x + s + a1 * dx, y + s - v1 + a1 * dy), (x + s + a0 * dx, y + s - v1 + a0 * dy)])
            cols.append(Z[-1, j, n - 1 - int(i)] if False else Z[-1, j, i])     # right face
    fc = CMAP(NORM(np.array(cols)))
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=fc, lw=0.15, zorder=3))
    outline = [[(x, y), (x + s, y), (x + s, y + s), (x, y + s), (x, y)],
               [(x, y), (x + dx, y + dy), (x + s + dx, y + dy), (x + s, y)],
               [(x + s + dx, y + dy), (x + s + dx, y + s + dy), (x + s, y + s)]]
    ax.add_collection(LineCollection(outline, colors="#4D5562", lw=0.5, zorder=4))


def irmof(cx, cy, size):
    """IRMOF-1 cage in polyhedral style: ZnO4 tetrahedra and BDC linkers (H omitted)."""
    lat, frac, el = G["lat"], G["frac"], G["el"]
    a1, a2, a3 = lat
    Cc = np.array([-a1 + a2 + a3, a1 - a2 + a3, a1 + a2 - a3])
    Cu = Cc / np.linalg.norm(Cc, axis=1)[:, None]
    pts, els = [], []
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in range(-3, 4):
                pts.append((frac + np.array([i, j, k])) @ lat); els.append(el)
    P = np.concatenate(pts) @ Cu.T; E = np.concatenate(els)
    zn = P[E == "Zn"]
    oc = np.array([p for p in P[E == "O"] if (np.linalg.norm(zn - p, axis=1) < 2.1).sum() == 4])
    o = oc[np.argmin(np.linalg.norm(oc, axis=1))]
    h = np.linalg.norm(Cc[0]) / 2
    rel = P - o
    m = np.all((rel > -3.4) & (rel < h + 3.4), axis=1) & (E != "H")
    X, E = rel[m] - h / 2, E[m]
    a, b = np.radians(-22), np.radians(32)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ \
        np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Y = X @ R.T
    sc = size / (np.ptp(Y[:, :2], axis=0).max() + 2.0)
    to2d = lambda p: (cx + p[0] * sc, cy - p[1] * sc)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    items = []
    zi = np.where(E == "Zn")[0]
    for i in zi:
        nb = [j for j in np.where((E == "O") & (D[i] < 2.15))[0]]
        if len(nb) != 4:
            continue
        for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]):
            tri = [Y[nb[t]] for t in f]
            items.append((np.mean([p[2] for p in tri]), "f", [to2d(p) for p in tri]))
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            pair = {E[i], E[j]}
            if (pair == {"C"} and D[i, j] < 1.6) or (pair == {"C", "O"} and D[i, j] < 1.45):
                items.append(((Y[i, 2] + Y[j, 2]) / 2, "b", [to2d(Y[i]), to2d(Y[j])]))
    for i in range(len(X)):
        if E[i] in ("C", "O"):
            items.append((Y[i, 2], "a", (to2d(Y[i]), E[i])))
    items.sort(key=lambda t: t[0])
    for z, kind, g in items:
        if kind == "f":
            ax.add_patch(plt.Polygon(g, closed=True, fc="#6F8FC8", ec="#2E4A7A", lw=0.35, alpha=0.92, zorder=3))
        elif kind == "b":
            ax.plot(*zip(*g), color="#555555", lw=0.9 * size / 1.05, solid_capstyle="round", zorder=3)
        else:
            (x, y), e = g
            r = (0.022 if e == "C" else 0.026) * size / 1.05
            ax.add_patch(Circle((x, y), r, fc="#8C8C8C" if e == "C" else "#D7462F", ec="#333333", lw=0.25, zorder=3))


def graph_icon(x, y, sc=1.0):
    nodes = np.array([[0, 0], [0.26, -0.15], [0.30, 0.13], [-0.06, 0.24], [-0.24, -0.08]]) * sc
    cols = ["#C0392B", "#2E6DB4", "#2E6DB4", "#8FB3DD", "#E39A92"]
    for a_, b_ in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2)):
        ax.plot([x + nodes[a_, 0], x + nodes[b_, 0]], [y + nodes[a_, 1], y + nodes[b_, 1]], color="#6B6B6B",
                lw=0.9, zorder=3)
    for (dx, dy), c in zip(nodes, cols):
        ax.add_patch(Circle((x + dx, y + dy), 0.05 * sc, fc=c, ec="#333333", lw=0.4, zorder=4))


def draw():
    global ax
    # ------------------------------------------------------------------ (a)
    T(0.0, 0.08, "a", size=10, ha="left", bold=True)
    L = [0.52, 1.36, 2.20]
    irmof(0.60, 1.30, 1.05)
    T(0.60, 1.95, "IRMOF-1", size=7, bold=True)
    for yy in L:
        arr(1.13, 1.36, 1.40, yy)
    graph_icon(1.82, L[0] - 0.08, 0.95)
    T(1.80, L[0] + 0.33, "Crystal graph\nwith charges", size=6.6, linespacing=1.15)
    cube(1.60, L[1] - 0.17, 0.34)
    T(1.80, L[1] + 0.30, "Electrostatic grid", size=6.6)
    ax.add_patch(Rectangle((1.66, L[2] - 0.17), 0.26, 0.26, fc="#D5D9DF", ec="#4D5562", lw=0.6, zorder=3))
    ax.add_patch(plt.Polygon([(1.66, L[2] - 0.17), (1.74, L[2] - 0.25), (2.00, L[2] - 0.25), (1.92, L[2] - 0.17)],
                             fc="#E6E9ED", ec="#4D5562", lw=0.6, zorder=3))
    ax.add_patch(plt.Polygon([(1.92, L[2] - 0.17), (2.00, L[2] - 0.25), (2.00, L[2] + 0.01), (1.92, L[2] + 0.09)],
                             fc="#BFC5CD", ec="#4D5562", lw=0.6, zorder=3))
    T(1.80, L[2] + 0.22, "Cell volume", size=6.6)
    xe, we, he = 2.40, 0.86, 0.40
    arr(2.15, L[0], xe, L[0]); block(xe, L[0] - he / 2, we, he, "Graph\nencoder (b)", COL["graph"], COL["graphF"])
    arr(2.10, L[1], xe, L[1]); block(xe, L[1] - he / 2, we, he, "Grid\nencoder (c)", COL["grid"], COL["gridF"])
    arr(2.10, L[2], xe, L[2]); block(xe, L[2] - he / 2, we, he, "Volume\nencoder", COL["vol"], COL["volF"])
    arr(xe + we, L[1], 3.42, L[1])
    tokens(3.45, L[1] - 0.20, 0.40)
    T(3.65, L[1] + 0.30, "Patch tokens", size=6.5)
    arr(3.87, L[1], 4.02, L[1])
    block(4.03, L[1] - 0.25, 0.70, 0.50, "Pooling\n(mean, gate,\nor GCCA)", COL["pool"], COL["poolF"], size=6.6)
    xv = 4.92
    for yy, c, lab in ((L[0], COL["graph"], "G"), (L[1], COL["grid"], "E"), (L[2], COL["vol"], "V")):
        arr(xe + we if yy != L[1] else 4.73, yy, xv - 0.02, yy)
        vec(xv, yy - 0.145, 5, c)
        T(xv + 0.04, yy - 0.24, f"$\\mathbf{{h}}_\\mathrm{{{lab}}}$", size=7.5)
    arr(4.38, L[0], 4.38, L[1] - 0.25, color=COL["pool"], ls=(0, (3, 2)))
    xc = 5.30
    for yy in L:
        arr(xv + 0.085, yy, xc - 0.02, L[1], lw=0.7)
    vec(xc, L[1] - 0.435, 15, None, colors_=[COL["graph"]] * 5 + [COL["grid"]] * 5 + [COL["vol"]] * 5)
    xf = 5.88
    arr(xc + 0.085, L[1], xf - 0.30, L[1])
    block(xf - 0.29, L[1] - 0.24, 0.58, 0.48, "Fusion\nMLP", COL["fuse"], COL["fuseF"], size=6.6)
    arr(xf, L[1] + 0.24, xf, L[2] - 0.25)
    block(xf - 0.40, L[2] - 0.25, 0.80, 0.34, "Classifier\nhead", COL["fuse"], COL["fuseF"], size=6.6)
    T(xf, L[2] + 0.22, "$P$(hydrophilic)", size=7, bold=True)
    ax.plot([0.05, 6.45], [2.62, 2.62], color="#BFBFBF", lw=0.5)

    # ------------------------------------------------------------------ (b) graph encoder
    yT = 2.72
    T(0.0, yT + 0.08, "b", size=10, ha="left", bold=True)
    T(0.20, yT + 0.08, "Graph encoder", size=7.5, ha="left", bold=True)
    cx, cy = 0.66, yT + 0.86
    for (dx, dy), c in zip(((-0.36, -0.30), (0.38, -0.24), (0.36, 0.30), (-0.34, 0.32)),
                           ("#2E6DB4", "#E39A92", "#8FB3DD", "#C0392B")):
        arr(cx + dx * 0.80, cy + dy * 0.80, cx + dx * 0.30, cy + dy * 0.30, color="#6B6B6B")
        ax.add_patch(Circle((cx + dx, cy + dy), 0.07, fc=c, ec="#333333", lw=0.4, zorder=4))
    ax.add_patch(Circle((cx, cy), 0.09, fc="#F2C14E", ec="#333333", lw=0.6, zorder=4))
    T(1.20, yT + 0.70, "Nodes: element features\nand embedded charge", size=6.5, ha="left", linespacing=1.2)
    T(1.20, yT + 1.08, "Edges: interatomic\ndistance", size=6.5, ha="left", linespacing=1.2)
    arr(cx, yT + 1.30, cx, yT + 1.72, lw=0.6)
    block(0.12, yT + 1.74, 2.24, 0.30, "$N$ convolution layers, then mean over atoms $\\rightarrow$ $\\mathbf{h}_\\mathrm{G}$",
          COL["graph"], COL["graphF"], size=6.5)

    # ------------------------------------------------------------------ (c) grid encoder
    gx = 2.48
    T(gx, yT + 0.08, "c", size=10, ha="left", bold=True)
    T(gx + 0.18, yT + 0.08, "Grid encoder", size=7.5, ha="left", bold=True)
    cube(gx + 0.15, yT + 0.42, 0.32)
    arr(gx + 0.62, yT + 0.62, gx + 0.90, yT + 0.62)
    tokens(gx + 0.92, yT + 0.42, 0.42)
    T(gx + 0.76, yT + 0.98, "Patch embedding", size=6.4)
    arr(gx + 0.76, yT + 1.08, gx + 0.76, yT + 1.26, lw=0.6)
    block(gx + 0.17, yT + 1.27, 1.18, 0.36, "LayerNorm, MLP\n(residual)", COL["grid"], "white", size=6.5, r=0.03)
    arr(gx + 0.76, yT + 1.63, gx + 0.76, yT + 1.98, lw=0.6)
    T(gx + 0.76, yT + 2.09, "Patch tokens", size=6.8)

    # ------------------------------------------------------------------ (d) gate pooling
    dx = 3.98
    T(dx, yT + 0.08, "d", size=10, ha="left", bold=True)
    T(dx + 0.18, yT + 0.08, "Gate pooling", size=7.5, ha="left", bold=True)
    vec(dx + 0.28, yT + 0.32, 5, COL["graph"]); T(dx + 0.32, yT + 0.70, "$\\mathbf{h}_\\mathrm{G}$", size=7)
    arr(dx + 0.38, yT + 0.47, dx + 0.52, yT + 0.47)
    block(dx + 0.53, yT + 0.36, 0.58, 0.22, "Gate", COL["pool"], "white", size=6.5, r=0.03)
    arr(dx + 0.82, yT + 0.58, dx + 0.82, yT + 0.80)
    vec(dx + 0.78, yT + 0.81, 5, COL["pool"])
    tokens(dx + 0.18, yT + 0.86, 0.36)
    T(dx + 0.65, yT + 1.03, "$\\odot$", size=9)
    arr(dx + 0.62, yT + 1.28, dx + 0.62, yT + 1.56)
    block(dx + 0.20, yT + 1.57, 0.85, 0.32, "Mean over\ntokens", COL["pool"], COL["poolF"], size=6.4, r=0.03)
    arr(dx + 0.62, yT + 1.89, dx + 0.62, yT + 2.00)
    T(dx + 0.62, yT + 2.09, "$\\mathbf{h}_\\mathrm{E}$", size=7)

    # ------------------------------------------------------------------ (e) GCCA pooling
    qx = 5.26
    T(qx, yT + 0.08, "e", size=10, ha="left", bold=True)
    T(qx + 0.18, yT + 0.08, "GCCA pooling", size=7.5, ha="left", bold=True)
    vec(qx + 0.28, yT + 0.32, 5, COL["graph"]); T(qx + 0.32, yT + 0.70, "$\\mathbf{h}_\\mathrm{G}$", size=7)
    arr(qx + 0.38, yT + 0.47, qx + 0.52, yT + 0.47)
    block(qx + 0.53, yT + 0.36, 0.58, 0.22, "Query", COL["pool"], "white", size=6.5, r=0.03)
    wts = np.random.default_rng(4).beta(0.6, 2.0, (6, 6)) * 0.9 + 0.05
    tokens(qx + 0.18, yT + 0.86, 0.36, weights=wts)
    arr(qx + 0.82, yT + 0.58, qx + 0.57, yT + 0.86, lw=0.7)
    T(qx + 0.62, yT + 1.04, "Attention\nweights", size=6.4, ha="left", linespacing=1.15)
    arr(qx + 0.62, yT + 1.28, qx + 0.62, yT + 1.56)
    block(qx + 0.20, yT + 1.57, 0.85, 0.32, "Weighted sum\n(multi-head)", COL["pool"], COL["poolF"], size=6.4, r=0.03)
    arr(qx + 0.62, yT + 1.89, qx + 0.62, yT + 2.00)
    T(qx + 0.62, yT + 2.09, "$\\mathbf{h}_\\mathrm{E}$", size=7)

    fig.savefig("figures/Scheme1.pdf")
    fig.savefig("figures/Scheme1.png", dpi=250)
    print("written")


if __name__ == "__main__":
    draw()
