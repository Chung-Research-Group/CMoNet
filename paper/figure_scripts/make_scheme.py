"""Scheme 1 of the CMoNet manuscript as a vector figure (PDF), drawn with matplotlib.

Panel a: IRMOF-1 cage rendered from its CoRE MOF CIF (cmonet_art.irmof_cage), its three inputs, the
encoders, pooling, fusion and regression head. Panel b: graph encoder, drawn on a BDC linker of IRMOF-1 with
the nodes coloured by PACMAN charge. Panels c-e: grid encoder, gate pooling and GCCA pooling.
Asset: data/irmof1_grid.npz (IRMOF-1 structure with PACMAN charges and its electrostatic grid at 0.5 A spacing,
paper/scripts/make_irmof1_grid.py). Coordinates are in inches from the top-left corner of a 6.5 x 5.0 in
canvas. Text sizes: panel letters 10 pt, panel titles 7.5 pt, labels 7 pt, small labels 6.5 pt.
Run by paper/build.sh in the build folder paper/_build (this script in scripts/, its inputs in data/):
  python3 -I scripts/make_scheme.py [OUTDIR]
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from figstyle import INK  # noqa: E402  (also sets fonts)
import cmonet_art as art  # noqa: E402

W, H = 6.5, 5.0
F_LET, F_TIT, F_LAB, F_SMA = 10, 7.5, 7, 6.5
COL = dict(graph="#1B7F79", graphF="#E7F3F2", grid="#2F6DB5", gridF="#E9F0F9", vol="#5F6B7A", volF="#EEF0F3",
           pool="#6A51A3", poolF="#F0EBF7", fuse="#2F3E4E", fuseF="#ECEFF3", line="#3A3A3A")
G = np.load(ROOT / "data/irmof1_grid.npz")
ACC = G["accessible"].reshape(37, 37, 37)
_phi = G["phi"][G["accessible"]]
Z = np.clip(((G["phi"] - _phi.mean()) / _phi.std()).reshape(37, 37, 37), -3, 3)
BLANK = "#E3E6EA"                                       # inaccessible grid points
# the grid is periodic: the cube glyph shows it with the origin shifted by 9 points so that its faces cut
# through the pores rather than along the framework
ZC = np.roll(Z, 9, axis=(0, 1, 2))
ACCC = np.roll(ACC, 9, axis=(0, 1, 2))
CMAP, NORM = plt.colormaps["RdBu_r"], colors.Normalize(-3, 3)

P_, E_, Q_, A_, _ = art.load_irmof(ROOT / "data/irmof1_grid.npz")
CAGE = art.build_cage(P_, E_, A_)                       # X, S, r_cage, h, stubs
CELL = art.build_cell(P_, E_, A_)                       # X, S, r_cage, a, outside
FRAG = art.linker_fragment(P_, E_, Q_)                  # xy, S, q, bonds, dangling, normal

fig = ax = None


def inset(x, y, w, h):
    """Axes covering the box (x, y, w, h) in inches, y measured from the top."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def T(x, y, s, size=F_LAB, ha="center", va="center", bold=False, color=INK, **kw):
    """Text at a position in inches."""
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, fontweight="bold" if bold else "normal", color=color, **kw)


def box(x, y, w, h, ec, fc, lw=0.8, ls="-", r=0.05, z=2):
    """Rounded box."""
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", ec=ec, fc=fc,
                                lw=lw, ls=ls, zorder=z))


def block(x, y, w, h, s, ec, fc, size=F_LAB, **kw):
    """Rounded box with a centred label."""
    box(x, y, w, h, ec, fc, **kw)
    T(x + w / 2, y + h / 2, s, size=size, linespacing=1.15, zorder=3)


def arr(x1, y1, x2, y2, color=None, lw=0.8, ls="-", head=True, ms=6):
    """Arrow."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if head else "-", mutation_scale=ms,
                                 lw=lw, color=color or COL["line"], ls=ls, shrinkA=0, shrinkB=0, zorder=4))


def vec(x, y, n, color, w=0.075, h=0.058, colors_=None):
    """Column of small squares (a feature vector)."""
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * h), w, h, fc=(colors_[i] if colors_ else color), ec="white", lw=0.4,
                               zorder=3))


def tokens(x, y, size, weights=None):
    """Grid tokens drawn as a coarse map of the potential."""
    g = size / 6
    P = Z[:30, :30, :30].reshape(6, 5, 6, 5, 6, 5).mean(axis=(1, 3, 5))[:, :, -1]
    for r in range(6):
        for c in range(6):
            fc = CMAP(NORM(np.clip(P[r, c] * 3, -3, 3))) if weights is None else plt.colormaps["Purples"](weights[r, c])
            ax.add_patch(Rectangle((x + c * g, y + r * g), g * 0.88, g * 0.88, fc=fc, ec="#7F8C9A", lw=0.25, zorder=3))


def cube(x, y, s, d=0.42):
    """Vector oblique view of the standardized potential on three faces of the IRMOF-1 grid."""
    n = 37
    polys, cols, accs = [], [], []
    dx, dy = d * s * 0.62, -d * s * 0.5
    for i in range(n):
        for j in range(n):
            u0, u1, v0, v1 = i / n * s, (i + 1) / n * s, j / n * s, (j + 1) / n * s
            polys.append([(x + u0, y + s - v0), (x + u1, y + s - v0), (x + u1, y + s - v1), (x + u0, y + s - v1)])
            cols.append(ZC[i, 0, j]); accs.append(ACCC[i, 0, j])                  # front face
            a0, a1 = j / n, (j + 1) / n
            polys.append([(x + u0 + a0 * dx, y + a0 * dy), (x + u1 + a0 * dx, y + a0 * dy),
                          (x + u1 + a1 * dx, y + a1 * dy), (x + u0 + a1 * dx, y + a1 * dy)])
            cols.append(ZC[i, j, -1]); accs.append(ACCC[i, j, -1])                # top face
            w0, w1 = u0, u1                                                     # height on the right face
            polys.append([(x + s + a0 * dx, y + s - w0 + a0 * dy), (x + s + a1 * dx, y + s - w0 + a1 * dy),
                          (x + s + a1 * dx, y + s - w1 + a1 * dy), (x + s + a0 * dx, y + s - w1 + a0 * dy)])
            cols.append(ZC[-1, j, i]); accs.append(ACCC[-1, j, i])                # right face
    fc = CMAP(colors.Normalize(-1.5, 1.5)(np.array(cols)))
    acc = np.array(accs)
    fc[~acc] = colors.to_rgba(BLANK)
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=fc, lw=0.15, zorder=3))
    outline = [[(x, y), (x + s, y), (x + s, y + s), (x, y + s), (x, y)],
               [(x, y), (x + dx, y + dy), (x + s + dx, y + dy), (x + s, y)],
               [(x + s + dx, y + dy), (x + s + dx, y + s + dy), (x + s, y + s)]]
    ax.add_collection(LineCollection(outline, colors="#4D5562", lw=0.5, zorder=4))


def irmof(cx, cy, size):
    """IRMOF-1 cage seen face-on along a cube axis in perspective (ball-and-stick, ZnO4 tetrahedra, cage as a
    sphere), centred at (cx, cy) in inches."""
    a = inset(cx - size / 2, cy - size / 2, size, size)
    X, S, rc, _, stubs = CAGE
    art.irmof_cage(a, X, S, rc, stubs, view=(0, 0), D=26.0, fog=0.68, pad=0.4, sphere_alpha=(0.13, 0.06))
    return a


def frag_box(x, y, w, pad=0.5):
    """Inset sized to the aspect ratio of the linker fragment; returns the axes and the scale (in per A)."""
    xy = FRAG[0]
    ext = np.ptp(xy, axis=0) + 2 * pad
    h = w * ext[1] / ext[0]
    return inset(x, y, w, h), h, w / ext[0]


def graph_mini(x, y, w):
    """Small crystal-graph glyph for panel a: the BDC linker, nodes coloured by charge."""
    xy, S, q, bonds, dang, _ = FRAG
    a, h, _ = frag_box(x, y, w, pad=0.45)
    art.charged_graph(a, xy, S, q, bonds, dang, node_scale=1.05, edge_lw=0.55, pad=0.45, dang_on=False)
    return h


def charge_bar(x, y, w, h=0.055, label=True):
    """Color bar of the partial charges."""
    n = 48
    for k in range(n):
        qv = -art.QLIM + 2 * art.QLIM * (k + 0.5) / n
        ax.add_patch(Rectangle((x + k * w / n, y), w / n * 1.02, h, fc=art.qcolor(qv), ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#4D5562", lw=0.4, zorder=4))
    for t in (-1, 0, 1):
        xt = x + (t + art.QLIM) / (2 * art.QLIM) * w
        ax.plot([xt, xt], [y + h, y + h + 0.03], color="#4D5562", lw=0.4, zorder=4)
        T(xt, y + h + 0.095, {-1: "−1", 0: "0", 1: "+1"}[t], size=F_SMA)
    if label:
        T(x + w + 0.06, y + h / 2, "Partial charge $q$ (e)", size=F_SMA, ha="left")


def layer_stack(x, y, w, h, n=3, dx=0.05, dy=0.045):
    """Stacked sheets: n graph convolution layers."""
    xy = FRAG[0]
    for k in range(n - 1, -1, -1):
        x0, y0 = x + k * dx, y - k * dy
        sk = 0.10 * w
        poly = [(x0 + sk, y0), (x0 + w + sk, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        ax.add_patch(Polygon(poly, closed=True, fc=COL["graphF"] if k else "white", ec=COL["graph"], lw=0.7,
                             zorder=3 + (n - k) * 0.01))
    # mini graph on the front sheet
    pts = np.array([[0.20, 0.55], [0.40, 0.30], [0.62, 0.62], [0.80, 0.35], [0.45, 0.78]])
    qs = [0.95, -0.55, 0.60, -0.09, -1.04]
    for a_, b_ in ((0, 1), (1, 2), (2, 3), (2, 4), (0, 4)):
        ax.plot([x + pts[a_, 0] * w, x + pts[b_, 0] * w], [y + pts[a_, 1] * h, y + pts[b_, 1] * h], color="#7D8794",
                lw=0.5, zorder=3.2)
    for (u, v), qq in zip(pts, qs):
        ax.add_patch(Circle((x + u * w, y + v * h), 0.022, fc=art.qcolor(qq), ec="#3A3F47", lw=0.35, zorder=3.3))


CELL_C = "#1F2A36"                                      # unit-cell outline, also used for the volume glyph


def irmof_cell(cx, cy, size):
    """Conventional cubic cell of IRMOF-1 seen face-on in one-point perspective, centred at (cx, cy)."""
    a = inset(cx - size / 2, cy - size / 2, size, size)
    X, S, rc, ac, out = CELL
    art.irmof_cell(a, X, S, rc, ac, out | (np.abs(X[:, 2]) > ac / 4 + 2.2), D=70.0, fog=0.62, out_fade=0.5,
                   cell_color=CELL_C, cell_lw=0.7, dash=0.8, gap=0.0, pad=0.3)
    return a


def dashed(x0, y0, x1, y1, color=CELL_C, lw=0.6, dash=(2.2, 1.6), z=3):
    """Dashed line."""
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=(0, dash), dash_capstyle="butt", zorder=z)


def solid(x0, y0, x1, y1, color=CELL_C, lw=0.7, z=3):
    """Solid line."""
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round", zorder=z)


def volume_glyph(x, y, s=0.30):
    """Triclinic cell drawn with the dashed outline of panel a, with its lattice vectors a, b, c from one
    corner. (x, y): lower-left corner of the front face, in inches (y down)."""
    va = np.array([s, 0.0])
    vb = np.array([0.42 * s, -0.30 * s])                 # into the page, drawn up and to the right
    vc = np.array([0.10 * s, -0.78 * s])                 # up, slightly tilted
    o = np.array([x, y])
    V = {k: o + sum(v for v, on in zip((va, vb, vc), k) if on) for k in itertools.product((0, 1), repeat=3)}
    ax.add_patch(Polygon([V[(0, 0, 0)], V[(1, 0, 0)], V[(1, 0, 1)], V[(0, 0, 1)]], closed=True, fc="#F1F3F5",
                         ec="none", zorder=2.5))
    ax.add_patch(Polygon([V[(0, 0, 1)], V[(1, 0, 1)], V[(1, 1, 1)], V[(0, 1, 1)]], closed=True, fc="#E6E9ED",
                         ec="none", zorder=2.5))
    ax.add_patch(Polygon([V[(1, 0, 0)], V[(1, 1, 0)], V[(1, 1, 1)], V[(1, 0, 1)]], closed=True, fc="#D9DDE2",
                         ec="none", zorder=2.5))
    for k0, k1 in itertools.combinations(V, 2):
        if sum(abs(p - q) for p, q in zip(k0, k1)) != 1:
            continue
        hidden = k0 == (0, 1, 0) or k1 == (0, 1, 0)
        if hidden:
            dashed(*V[k0], *V[k1], color="#9AA2AC", lw=0.5, dash=(1.6, 1.4))
        else:
            solid(*V[k0], *V[k1], lw=0.7)
    for v, lab, off in ((va, "$\\mathbf{a}$", (0.0, 0.085)), (vb, "$\\mathbf{b}$", (0.07, 0.035)),
                        (vc, "$\\mathbf{c}$", (-0.07, 0.0))):
        ax.add_patch(FancyArrowPatch(tuple(o), tuple(o + v), arrowstyle="-|>", mutation_scale=5, lw=0.8,
                                     color="#C4622D", shrinkA=0, shrinkB=0, zorder=4))
        T(*(o + v * 0.55 + np.array(off)), lab, size=F_SMA, color="#C4622D")


def branch(x0, xs, ys, y_from, x1):
    """Trunk from (x0, y_from) to a spine at xs and arrows from the spine to x1 at the heights ys."""
    ax.plot([x0, xs], [y_from, y_from], color=COL["line"], lw=0.8, solid_capstyle="butt", zorder=4)
    ax.plot([xs, xs], [min(ys), max(ys)], color=COL["line"], lw=0.8, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((xs, y_from), 0.018, fc=COL["line"], ec="none", zorder=4))
    for yy in ys:
        arr(xs, yy, x1, yy)


def panel_a():
    """Panel a: overall architecture."""
    T(0.0, 0.08, "a", size=F_LET, ha="left", bold=True)
    L = [0.50, 1.33, 2.16]
    irmof_cell(0.80, L[1], 1.50)
    T(0.80, L[1] + 0.87, "IRMOF-1", bold=True)
    solid(0.42, L[1] + 1.03, 0.63, L[1] + 1.03)
    T(0.67, L[1] + 1.03, "unit cell", size=F_SMA, ha="left", color="#4D5562")
    branch(1.57, 1.67, L, L[1], 1.84)
    xg = 2.25                                            # centre of the input glyphs
    # charged crystal graph
    xy = FRAG[0]
    wg = 0.70
    hg = wg * (np.ptp(xy[:, 1]) + 0.9) / (np.ptp(xy[:, 0]) + 0.9)
    graph_mini(xg - wg / 2, L[0] - hg / 2, wg)
    T(xg, L[0] + 0.25, "Charged crystal graph")
    T(xg, L[0] + 0.37, "atoms, bonds, charges $q_i$", size=F_SMA, color="#4D5562")
    # electrostatic grid
    cube(xg - 0.21, L[1] - 0.15, 0.30)
    T(xg, L[1] + 0.25, "Electrostatic grid")
    T(xg, L[1] + 0.37, "$\\phi$, $\\mathbf{E}=-\\nabla\\phi$ from all $q_j$", size=F_SMA, color="#4D5562")
    # cell volume
    volume_glyph(xg - 0.20, L[2] + 0.07, s=0.27)
    T(xg, L[2] + 0.25, "Cell volume")
    T(xg, L[2] + 0.37, "$V=\\mathbf{a}\\cdot(\\mathbf{b}\\times\\mathbf{c})$", size=F_SMA, color="#4D5562")
    xe, we, he = 2.78, 0.72, 0.40
    for yy, lab, c, fc in ((L[0], "Graph\nencoder (b)", COL["graph"], COL["graphF"]),
                           (L[1], "Grid\nencoder (c)", COL["grid"], COL["gridF"]),
                           (L[2], "Volume\nencoder", COL["vol"], COL["volF"])):
        arr(2.62, yy, xe, yy)
        block(xe, yy - he / 2, we, he, lab, c, fc)
    arr(xe + we, L[1], 3.58, L[1])
    tokens(3.60, L[1] - 0.19, 0.38)
    T(3.79, L[1] + 0.30, "Patch tokens")
    arr(3.99, L[1], 4.08, L[1])
    block(4.09, L[1] - 0.25, 0.68, 0.50, "Pooling\n(mean, gate,\nor GCCA)", COL["pool"], COL["poolF"])
    xv = 4.95
    for yy, c, lab in ((L[0], COL["graph"], "G"), (L[1], COL["grid"], "E"), (L[2], COL["vol"], "V")):
        arr(xe + we if yy != L[1] else 4.77, yy, xv - 0.02, yy)
        vec(xv, yy - 0.145, 5, c)
        T(xv + 0.04, yy - 0.24, f"$\\mathbf{{h}}_\\mathrm{{{lab}}}$", size=F_TIT)
    arr(4.43, L[0], 4.43, L[1] - 0.25, color=COL["pool"], ls=(0, (3, 2)))
    xc = 5.27
    for yy in L:
        arr(xv + 0.085, yy, xc - 0.02, L[1], lw=0.7)
    vec(xc, L[1] - 0.435, 15, None, colors_=[COL["graph"]] * 5 + [COL["grid"]] * 5 + [COL["vol"]] * 5)
    xf = 5.92
    arr(xc + 0.085, L[1], xf - 0.29, L[1])
    block(xf - 0.28, L[1] - 0.24, 0.56, 0.48, "Fusion\nMLP", COL["fuse"], COL["fuseF"])
    arr(xf, L[1] + 0.24, xf, L[2] - 0.20)
    block(xf - 0.42, L[2] - 0.20, 0.84, 0.34, "Regression\nhead", COL["fuse"], COL["fuseF"])
    T(xf, L[2] + 0.27, "$\\log_{10}K_\\mathrm{H}$", size=F_TIT, bold=True)
    ax.plot([0.05, 6.45], [2.62, 2.62], color="#BFBFBF", lw=0.5)


def panel_b(yT):
    """Panel b: graph encoder on a linker of IRMOF-1."""
    T(0.0, yT + 0.08, "b", size=F_LET, ha="left", bold=True)
    T(0.20, yT + 0.08, "Graph encoder", size=F_TIT, ha="left", bold=True)
    xy, S, q, bonds, dang, _ = FRAG
    a, hf, sc = frag_box(0.10, yT + 0.20, 2.20, pad=0.5)
    hi = [k for k in range(len(S)) if S[k] == "C" and abs(q[k] - 0.602) < 0.01 and xy[k, 0] < 0][0]
    nb = sorted({j for i, j in bonds if i == hi} | {i for i, j in bonds if j == hi})
    jlab = [j for j in nb if S[j] == "O" and xy[j, 1] > xy[hi, 1]][0]
    art.charged_graph(a, xy, S, q, bonds, dang, node_scale=1.0, edge_lw=1.0, highlight=(hi, nb),
                      msg_color=COL["graph"], pad=0.5, elem_labels=True, label_size=F_SMA)
    a.text(xy[hi, 0] - 0.66, xy[hi, 1], "$i$", fontsize=F_TIT, ha="center", va="center", color=COL["graph"],
           fontweight="bold", zorder=7)
    a.text(xy[jlab, 0] + 0.52, xy[jlab, 1] + 0.42, "$j$", fontsize=F_TIT, ha="center", va="center",
           color=COL["graph"], fontweight="bold", zorder=7)
    y2 = yT + 0.20 + hf + 0.08
    charge_bar(0.18, y2, 0.62)
    arr(1.36, yT + 0.08, 1.56, yT + 0.08, color=COL["graph"], lw=1.3, ms=6)
    T(1.60, yT + 0.08, "Message $j\\rightarrow i$", size=F_SMA, ha="left")
    # message vector, convolution layers, mean over atoms
    y3 = y2 + 0.30
    T(0.12, y3, "Message $\\mathbf{z}_{ij}$", size=F_SMA, ha="left")
    segs = [("$\\mathbf{v}_i$", 0.14, COL["graph"]), ("$\\mathbf{v}_j$", 0.14, "#7FC1BB"),
            ("$\\mathbf{u}_{ij}$", 0.14, "#9AA3AD"), ("MLP($q$)", 0.30, None)]
    xs, yb, hb = 0.12, y3 + 0.09, 0.10
    for lab, w, c in segs:
        if c is None:
            for k in range(8):
                ax.add_patch(Rectangle((xs + k * w / 8, yb), w / 8 * 1.02, hb, fc=art.qcolor(-1.0 + 2.0 * (k + 0.5) / 8),
                                       ec="none", zorder=3))
        else:
            ax.add_patch(Rectangle((xs, yb), w, hb, fc=c, ec="none", zorder=3))
        ax.add_patch(Rectangle((xs, yb), w, hb, fc="none", ec="white", lw=0.8, zorder=3.5))
        T(xs + w / 2, yb + hb + 0.10, lab, size=F_SMA)
        xs += w
    ax.add_patch(Rectangle((0.12, yb), xs - 0.12, hb, fc="none", ec="#4D5562", lw=0.4, zorder=4))
    arr(xs + 0.05, yb + hb / 2, xs + 0.20, yb + hb / 2)
    xl = xs + 0.24
    layer_stack(xl, yb - 0.06, 0.40, 0.20)
    T(xl + 0.50, yb - 0.17, "$\\times N$", size=F_LAB, ha="left")
    T(xl + 0.24, yb + 0.30, "Graph\nconvolution", size=F_SMA, linespacing=1.1)
    xm = xl + 0.60
    arr(xm - 0.08, yb + hb / 2, xm + 0.04, yb + hb / 2)
    block(xm + 0.05, yb - 0.06, 0.38, 0.22, "Mean", COL["graph"], COL["graphF"], r=0.03)
    T(xm + 0.24, yb + 0.30, "over atoms", size=F_SMA)
    arr(xm + 0.43, yb + hb / 2, xm + 0.52, yb + hb / 2)
    vec(xm + 0.535, yb + hb / 2 - 0.145, 5, COL["graph"])
    T(xm + 0.575, yb + 0.25, "$\\mathbf{h}_\\mathrm{G}$", size=F_TIT)
    T(1.20, yb + 0.53, "$\\mathbf{v}_i \\leftarrow \\mathbf{v}_i + \\sum_j\\, "
      "\\sigma(\\mathbf{z}_{ij}\\mathbf{W}_\\mathrm{f})\\odot g(\\mathbf{z}_{ij}\\mathbf{W}_\\mathrm{s})$",
      size=F_LAB)


def panel_c(yT):
    """Panel c: grid encoder."""
    gx = 2.48
    T(gx, yT + 0.08, "c", size=F_LET, ha="left", bold=True)
    T(gx + 0.18, yT + 0.08, "Grid encoder", size=F_TIT, ha="left", bold=True)
    cube(gx + 0.15, yT + 0.42, 0.32)
    arr(gx + 0.62, yT + 0.62, gx + 0.90, yT + 0.62)
    tokens(gx + 0.92, yT + 0.42, 0.42)
    T(gx + 0.76, yT + 0.98, "Patch embedding")
    arr(gx + 0.76, yT + 1.08, gx + 0.76, yT + 1.26, lw=0.6)
    block(gx + 0.17, yT + 1.27, 1.18, 0.36, "LayerNorm, MLP\n(residual)", COL["grid"], "white", r=0.03)
    arr(gx + 0.76, yT + 1.63, gx + 0.76, yT + 1.98, lw=0.6)
    T(gx + 0.76, yT + 2.09, "Patch tokens")


def panel_d(yT):
    """Panel d: gate pooling."""
    dx = 3.98
    T(dx, yT + 0.08, "d", size=F_LET, ha="left", bold=True)
    T(dx + 0.18, yT + 0.08, "Gate pooling", size=F_TIT, ha="left", bold=True)
    vec(dx + 0.28, yT + 0.32, 5, COL["graph"]); T(dx + 0.32, yT + 0.70, "$\\mathbf{h}_\\mathrm{G}$", size=F_LAB)
    arr(dx + 0.38, yT + 0.47, dx + 0.52, yT + 0.47)
    block(dx + 0.53, yT + 0.36, 0.58, 0.22, "Gate", COL["pool"], "white", r=0.03)
    arr(dx + 0.82, yT + 0.58, dx + 0.82, yT + 0.80)
    vec(dx + 0.78, yT + 0.81, 5, COL["pool"])
    tokens(dx + 0.18, yT + 0.86, 0.36)
    T(dx + 0.65, yT + 1.03, "$\\odot$", size=9)
    arr(dx + 0.62, yT + 1.28, dx + 0.62, yT + 1.56)
    block(dx + 0.20, yT + 1.57, 0.85, 0.32, "Mean over\ntokens", COL["pool"], COL["poolF"], r=0.03)
    arr(dx + 0.62, yT + 1.89, dx + 0.62, yT + 2.00)
    T(dx + 0.62, yT + 2.09, "$\\mathbf{h}_\\mathrm{E}$", size=F_LAB)


def panel_e(yT):
    """Panel e: GCCA pooling."""
    qx = 5.26
    T(qx, yT + 0.08, "e", size=F_LET, ha="left", bold=True)
    T(qx + 0.18, yT + 0.08, "GCCA pooling", size=F_TIT, ha="left", bold=True)
    vec(qx + 0.28, yT + 0.32, 5, COL["graph"]); T(qx + 0.32, yT + 0.70, "$\\mathbf{h}_\\mathrm{G}$", size=F_LAB)
    arr(qx + 0.38, yT + 0.47, qx + 0.52, yT + 0.47)
    block(qx + 0.53, yT + 0.36, 0.58, 0.22, "Query", COL["pool"], "white", r=0.03)
    wts = np.random.default_rng(4).beta(0.6, 2.0, (6, 6)) * 0.9 + 0.05
    tokens(qx + 0.18, yT + 0.86, 0.36, weights=wts)
    arr(qx + 0.82, yT + 0.58, qx + 0.57, yT + 0.86, lw=0.7)
    T(qx + 0.62, yT + 1.04, "Attention\nweights", ha="left", linespacing=1.15)
    arr(qx + 0.62, yT + 1.28, qx + 0.62, yT + 1.56)
    block(qx + 0.20, yT + 1.57, 0.85, 0.32, "Weighted sum\n(multi-head)", COL["pool"], COL["poolF"], r=0.03)
    arr(qx + 0.62, yT + 1.89, qx + 0.62, yT + 2.00)
    T(qx + 0.62, yT + 2.09, "$\\mathbf{h}_\\mathrm{E}$", size=F_LAB)


def draw():
    """Draw Scheme 1."""
    global fig, ax
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    panel_a()
    yT = 2.72
    panel_b(yT)
    panel_c(yT)
    panel_d(yT)
    panel_e(yT)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    draw()
    fig.savefig(out / "Scheme1.pdf")
    fig.savefig(out / "Scheme1.png", dpi=300)
    print("written", out / "Scheme1.pdf")
