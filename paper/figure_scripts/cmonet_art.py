"""Vector renderings for Scheme 1 and the TOC graphic of the CMoNet manuscript.

irmof_cage:     IRMOF-1 cage (8 Zn4O(CO2)6 SBUs, 12 BDC linkers) as shaded ball-and-stick with ZnO4
                tetrahedra and the cage drawn as a translucent sphere; perspective view with depth fog.
charged_graph:  a BDC linker bridging two Zn2O edges of the SBU, drawn as a crystal-graph fragment with
                the nodes coloured by PACMAN partial charge.
Both are drawn into their own matplotlib axes with an equal aspect ratio (units: angstrom) and contain no
raster image. Coordinates and charges come from data/irmof1_grid.npz (CoRE MOF CIF of IRMOF-1 with
PACMAN charges). The ball-and-stick style follows the painter's-algorithm method of the MOF-topology figure:
each atom is a stack of circles, each bond two shaded half-bonds, all items sorted by depth.
"""
import itertools
from itertools import combinations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.spatial import cKDTree

COL = {"Zn": "#8A93A6", "O": "#D2453F", "C": "#4A4A4A", "H": "#EDEDED"}
RAD = {"Zn": 0.60, "O": 0.46, "C": 0.40, "H": 0.27}
VDW = {"Zn": 1.39, "O": 1.52, "C": 1.70, "H": 1.20}          # Bondi radii, for the cage diameter only
BMAX = {("C", "C"): 1.62, ("C", "O"): 1.45, ("C", "H"): 1.20, ("O", "Zn"): 2.20}
POLY = "#3F6FA8"
CAGE = "#F2C14E"
CMAP_Q = plt.colormaps["RdBu_r"]
QLIM = 1.2


# ---------------------------------------------------------------------------- structure
def load_irmof(path):
    """Cartesian coordinates of IRMOF-1 in the cubic frame, the cubic cell edge, elements and charges."""
    G = np.load(path)
    lat, frac, el, q = G["lat"], G["frac"], G["el"].astype(str), G["q"]
    a1, a2, a3 = lat
    Cc = np.array([-a1 + a2 + a3, a1 - a2 + a3, a1 + a2 - a3])          # fcc primitive -> conventional
    a = np.linalg.norm(Cc, axis=1)
    Cu = Cc / a[:, None]
    sh = np.array(list(itertools.product(range(-3, 4), repeat=3)))
    P = ((frac[None] + sh[:, None]) @ lat).reshape(-1, 3) @ Cu.T
    E = np.tile(el, len(sh))
    Q = np.tile(q, len(sh))
    return P, E, Q, float(a.mean()), a


def mu4_oxygens(P, E):
    """Indices of the oxygen atoms bonded to four zinc atoms (the centres of the Zn4O clusters)."""
    zn = P[E == "Zn"]
    tz = cKDTree(zn)
    idx = np.where(E == "O")[0]
    return np.array([i for i in idx if len(tz.query_ball_point(P[i], 2.1)) == 4])


def bonds_in(pos, s):
    """Bonds: pairs of atoms closer than the maximum bond length of their element pair (BMAX)."""
    out = []
    for i, j in cKDTree(pos).query_pairs(2.25):
        key = tuple(sorted((s[i], s[j])))
        if key in BMAX and np.linalg.norm(pos[i] - pos[j]) < BMAX[key]:
            out.append((int(i), int(j)))
    return out


def free_radius(P, E, c):
    """Radius of the largest sphere at c that does not overlap the Bondi spheres of the atoms."""
    d = np.linalg.norm(P - c, axis=1) - np.array([VDW[e] for e in E])
    return float(d.min())


def build_cage(P, E, a):
    """Atoms of one cubic cage: 8 corner SBUs Zn4O(CO2)6 and the 12 C6H4 rings on the cube edges.
    The larger of the two kinds of cage is chosen. a: cubic cell edge. Returns positions relative to the
    cage centre, elements, the cage radius, the cube edge and the outward carboxylate stubs."""
    o4 = mu4_oxygens(P, E)
    o = P[o4[np.argmin(np.linalg.norm(P[o4] - P.mean(0), axis=1))]]
    h = a / 2                                                            # SBU-SBU distance
    best = None
    for sx in (1, -1):
        c = o + np.array([sx * h / 2, h / 2, h / 2])
        r = free_radius(P, E, c)
        if best is None or r > best[0]:
            best = (r, c)
    rcage, c = best
    rel = P - c
    corners = np.array(list(itertools.product((-h / 2, h / 2), repeat=3)))
    keep = np.zeros(len(P), bool)
    tree = cKDTree(rel)
    for k in corners:                                                    # SBUs at the corners
        for i in tree.query_ball_point(k, 4.0):
            keep[i] |= E[i] in ("Zn", "O", "C")
    for a_, b_ in combinations(range(8), 2):                             # rings on the 12 edges
        d = corners[b_] - corners[a_]
        if np.count_nonzero(np.abs(d) > 1) != 1:
            continue
        u = d / np.linalg.norm(d)
        t = (rel - corners[a_]) @ u
        perp = np.linalg.norm(rel - corners[a_] - np.outer(t, u), axis=1)
        keep |= (perp < 2.7) & (t > 3.6) & (t < h - 3.6) & np.isin(E, ["C", "H"])
    X, S = rel[keep], E[keep]
    # carboxylate carbons that point out of the cube: draw a short stub towards the next ring
    stubs = []
    for i in np.where(S == "C")[0]:
        nO = np.sum((S == "O") & (np.linalg.norm(X - X[i], axis=1) < 1.45))
        if nO != 2:
            continue
        nC = np.sum((S == "C") & (np.linalg.norm(X - X[i], axis=1) < 1.62)) - 1
        if nC == 0:
            k = corners[np.argmin(np.linalg.norm(corners - X[i], axis=1))]
            u = (X[i] - k) / np.linalg.norm(X[i] - k)
            stubs.append((i, X[i] + 0.75 * u))
    return X, S, rcage, h, stubs


def linker_fragment(P, E, Q):
    """One BDC linker with the two Zn2O edges it bridges (planar). Returns 2D coordinates (angstrom,
    long axis horizontal), elements, charges, bonds, and dangling bonds (atom index, 2D direction)."""
    o4 = mu4_oxygens(P, E)
    tree = cKDTree(P)
    centre = P.mean(0)
    cx = [i for i in np.where(E == "C")[0] if abs(Q[i] - 0.602) < 0.01]
    i0 = min(cx, key=lambda i: np.linalg.norm(P[i] - centre))
    # flood fill through C, O(carboxylate) and H from the carboxylate carbon
    lk, front = {i0}, [i0]
    while front:
        i = front.pop()
        for j in tree.query_ball_point(P[i], 1.62):
            if j in lk or E[j] == "Zn" or j in set(o4):
                continue
            key = tuple(sorted((E[i], E[j])))
            if key in BMAX and np.linalg.norm(P[i] - P[j]) < BMAX[key]:
                lk.add(j)
                front.append(j)
    lk = sorted(lk)
    ox = [i for i in lk if E[i] == "O"]
    zn = sorted({j for i in ox for j in tree.query_ball_point(P[i], 2.2) if E[j] == "Zn"})
    om = sorted({j for i in zn for j in tree.query_ball_point(P[i], 2.2) if j in set(o4)})
    idx = np.array(lk + zn + om)
    X, S, q = P[idx], E[idx], Q[idx]
    # plane of the fragment: long axis = carboxylate C ... carboxylate C
    cc = [k for k, i in enumerate(idx) if E[i] == "C" and abs(Q[i] - 0.602) < 0.01]
    ex = X[cc[1]] - X[cc[0]]
    ex /= np.linalg.norm(ex)
    Y = X - X.mean(0)
    _, _, vt = np.linalg.svd(Y)
    nrm = vt[2]
    ey = np.cross(nrm, ex)
    xy = np.c_[Y @ ex, Y @ ey]
    bonds = bonds_in(X, S)
    # dangling bonds: Zn to the other carboxylate O and mu4-O to the other Zn
    dang = []
    for k, i in enumerate(idx):
        if E[i] not in ("Zn", "O") or (E[i] == "O" and i not in set(om)):
            continue
        partner = "O" if E[i] == "Zn" else "Zn"
        for j in tree.query_ball_point(P[i], 2.2):
            if E[j] == partner and j not in set(idx):
                d = P[j] - P[i]
                dang.append((k, np.array([d @ ex, d @ ey]), abs(d @ nrm)))
    return xy, S, q, bonds, dang, nrm


# ---------------------------------------------------------------------------- drawing primitives
def rot(azim, elev):
    """Rotation matrix for an azimuth and an elevation (degrees)."""
    ca, sa = np.cos(np.radians(azim)), np.sin(np.radians(azim))
    ce, se = np.cos(np.radians(elev)), np.sin(np.radians(elev))
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    M = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    return Rx @ M @ Rz


def fogc(col, f):
    """Color mixed with white by the fraction f (depth cue)."""
    c = np.array(matplotlib.colors.to_rgb(col))
    return tuple(c + (1 - c) * f)


def ball(x, y, r, col, z, alpha=1.0, n=8, ec_lw=0.25):
    """Shaded sphere of an atom as patches with depth."""
    base = np.array(matplotlib.colors.to_rgb(col))
    its = [(z, Circle((x, y), r, fc=tuple(base * 0.60), ec=tuple(base * 0.42), lw=ec_lw, alpha=alpha))]
    for k in range(1, n + 1):
        t = k / n
        rr = r * (1 - 0.80 * t)
        off = 0.32 * r * t
        cc = base * (0.60 + 0.40 * t) + (1 - base) * (0.60 * t ** 2)
        its.append((z + 1e-4 * k, Circle((x - off, y + off), rr, fc=tuple(np.clip(cc, 0, 1)), ec="none",
                                         alpha=alpha)))
    return its


def half_bond(p, q, col, z, w, alpha=1.0):
    """Half of a bond, drawn in the color of its atom."""
    d = q - p
    L = np.linalg.norm(d)
    if L < 1e-6:
        return []
    n = np.array([-d[1], d[0]]) / L
    base = np.array(matplotlib.colors.to_rgb(col))
    body = [p + n * w, q + n * w, q - n * w, p - n * w]
    hi = [p + n * w * 0.55, q + n * w * 0.55, q + n * w * 0.08, p + n * w * 0.08]
    return [(z, Polygon(body, closed=True, fc=tuple(base * 0.80), ec=tuple(base * 0.52), lw=0.2, alpha=alpha)),
            (z + 1e-5, Polygon(hi, closed=True, fc=tuple(np.clip(base * 0.75 + 0.25, 0, 1)), ec="none",
                               alpha=alpha))]


def sphere(c, r, z, color, a_rim=0.16, a_core=0.10, n=14):
    """Translucent sphere (pore) as patches."""
    base = np.array(matplotlib.colors.to_rgb(color))
    its = [(z, Circle(c, r, fc=tuple(base), ec=tuple(base * 0.80), lw=0.35, alpha=a_rim))]
    for k in range(1, n):
        t = k / (n - 1)
        col = np.clip(base * (1 - 0.15 * t) + 0.45 * t ** 1.5, 0, 1)
        its.append((z + 1e-4 * k, Circle((c[0] - 0.30 * r * t, c[1] + 0.30 * r * t), r * (1 - 0.62 * t),
                                         fc=tuple(col), ec="none", alpha=a_core)))
    return its


def paint(ax, items):
    """Add patches to the axes in the order of their depth."""
    for _, art in sorted(items, key=lambda t: t[0]):
        art.set_clip_on(False)
        ax.add_patch(art)


# ---------------------------------------------------------------------------- IRMOF-1 cage
def irmof_cage(ax, X, S, rcage, stubs, view=(0, 0), D=30.0, fog=0.62, scale_r=1.0, bond_w=0.15,
               show_h=True, sphere_on=True, pad=0.6, sphere_alpha=(0.16, 0.10)):
    """Draw the cage into ax (equal aspect, axis off). X: positions relative to the cage centre."""
    R = rot(*view)
    Y = X @ R.T
    sc = D / (D - Y[:, 2])
    P = Y.copy()
    P[:, :2] *= sc[:, None]
    z = Y[:, 2]
    u = (z.max() - z) / np.ptp(z)
    t = np.clip((u - 0.25) / 0.55, 0, 1)
    fz = fog * t * t * (3 - 2 * t)
    keep = np.ones(len(S), bool) if show_h else (S != "H")
    items = []
    bonds = [(i, j) for i, j in bonds_in(X, S) if keep[i] and keep[j]]
    for i, j in bonds:
        m = 0.5 * (P[i] + P[j])
        items += half_bond(P[i][:2], m[:2], fogc(COL[S[i]], fz[i]), 0.5 * (P[i][2] + m[2]) - 0.05,
                           bond_w * sc[i])
        items += half_bond(m[:2], P[j][:2], fogc(COL[S[j]], fz[j]), 0.5 * (P[j][2] + m[2]) - 0.05,
                           bond_w * sc[j])
    for i, tip in stubs:                                    # carboxylate C -> next ring, fading out
        tp = tip @ R.T
        tsc = D / (D - tp[2])
        q2 = tp[:2] * tsc
        items += half_bond(P[i][:2], q2, fogc(COL["C"], min(1.0, fz[i] + 0.45)), 0.5 * (P[i][2] + tp[2]) - 0.05,
                           bond_w * sc[i])
    for i in np.where(keep)[0]:
        items += ball(P[i, 0], P[i, 1], RAD[S[i]] * scale_r * sc[i], fogc(COL[S[i]], fz[i]), P[i, 2])
    nbo = {}
    for i, j in bonds:
        if S[i] == "Zn" and S[j] == "O":
            nbo.setdefault(i, []).append(j)
        elif S[j] == "Zn" and S[i] == "O":
            nbo.setdefault(j, []).append(i)
    for i, o in nbo.items():
        if len(o) != 4:
            continue
        ff = float(fz[o].mean())
        alpha = max(0.18, 0.46 - 0.25 * min(1.0, ff / max(fog, 1e-9)))
        for f in combinations(o, 3):
            pts = P[list(f)]
            items.append((pts[:, 2].mean() + 0.02, Polygon(pts[:, :2], closed=True, fc=fogc(POLY, ff),
                                                           ec=fogc(POLY, 0.4 * ff), lw=0.3, alpha=alpha)))
    if sphere_on:
        items += sphere((0.0, 0.0), rcage, 0.0, CAGE, a_rim=sphere_alpha[0], a_core=sphere_alpha[1])
    paint(ax, items)
    ext = np.abs(P[:, :2]).max() + pad
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal")
    ax.axis("off")
    return P


# ---------------------------------------------------------------------------- charged crystal graph
def qcolor(q):
    """Color of a partial charge."""
    return CMAP_Q(0.5 + 0.5 * np.clip(q / QLIM, -1, 1))


NODE_R = {"Zn": 0.50, "O": 0.41, "C": 0.37, "H": 0.30}


def _lum(rgba):
    """Relative luminance of a color."""
    r, g, b = rgba[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def charged_graph(ax, xy, S, q, bonds, dang=(), rotate=0.0, node_scale=1.0, edge_lw=1.1, highlight=None,
                  msg_color="#1B7F79", pad=0.6, elem_labels=False, label_size=6.5, dang_on=True):
    """Crystal-graph fragment: nodes = atoms coloured by partial charge (RdBu_r, +-1.2 e), node size by
    element, edges = bonds. highlight=(i, [j, ...]) draws the messages j -> i along the edges."""
    c, s = np.cos(np.radians(rotate)), np.sin(np.radians(rotate))
    Rm = np.array([[c, -s], [s, c]])
    p = xy @ Rm.T
    rr = np.array([NODE_R[e] * node_scale for e in S])
    if dang_on:
        for k, d, dz in dang:
            d2 = Rm @ d
            L = np.linalg.norm(d2)
            if L < 0.6:
                continue
            e = p[k] + d2 / L * (rr[k] + 0.55)
            ax.plot([p[k, 0], e[0]], [p[k, 1], e[1]], color="#AEB5BE", lw=edge_lw * 0.8, ls=(0, (1.0, 1.4)),
                    solid_capstyle="round", dash_capstyle="round", zorder=1)
    hl = set()
    if highlight is not None:
        hi, nb = highlight
        hl = {(min(hi, j), max(hi, j)) for j in nb}
    for i, j in bonds:
        if (min(i, j), max(i, j)) in hl:
            continue
        ax.plot(*p[[i, j]].T, color="#8A939E", lw=edge_lw, solid_capstyle="round", zorder=2)
    if highlight is not None:
        hi, nb = highlight
        for j in nb:
            v = p[hi] - p[j]
            L = np.linalg.norm(v)
            u = v / L
            a0 = p[j] + u * rr[j]
            a1 = p[hi] - u * (rr[hi] + 0.17)
            ax.plot(*np.c_[a0, p[hi] - u * rr[hi]], color=msg_color, lw=edge_lw * 1.9, solid_capstyle="butt",
                    zorder=2.5)
            ax.annotate("", xy=p[hi] - u * (rr[hi] + 0.02), xytext=a1, zorder=5,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", lw=0.1,
                                        color=msg_color, shrinkA=0, shrinkB=0))
        ax.add_patch(Circle(p[hi], rr[hi] + 0.13, fc="none", ec=msg_color, lw=edge_lw * 1.1, zorder=4.5))
    for k in range(len(S)):
        fc = qcolor(q[k])
        ax.add_patch(Circle(p[k], rr[k], fc=fc, ec="#3A3F47", lw=0.45, zorder=4))
        if elem_labels:
            ax.text(p[k, 0], p[k, 1] - 0.01, S[k], fontsize=label_size, ha="center", va="center_baseline",
                    color="white" if _lum(fc) < 0.45 else "#222222", zorder=6)
    lo, hi_ = p.min(0) - pad, p.max(0) + pad
    ax.set_xlim(lo[0], hi_[0])
    ax.set_ylim(lo[1], hi_[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return p


# ---------------------------------------------------------------------------- IRMOF-1 unit cell
def build_cell(P, E, a, margin=1.6):
    """Atoms of one conventional cubic cell of IRMOF-1 centred on the larger cage: the 8 SBUs around the
    cage, the 12 linkers on its edges and the 24 linkers that leave it, whose rings are cut by the cell faces.
    Atoms up to `margin` beyond a face are kept so that these rings are drawn whole. Returns positions
    relative to the cage centre, elements, the cage radius, the cell edge, and a flag for atoms outside."""
    o4 = mu4_oxygens(P, E)
    o = P[o4[np.argmin(np.linalg.norm(P[o4] - P.mean(0), axis=1))]]
    h = a / 2
    best = None
    for sx in (1, -1):
        c = o + np.array([sx * h / 2, h / 2, h / 2])
        r = free_radius(P, E, c)
        if best is None or r > best[0]:
            best = (r, c)
    rcage, c = best
    rel = P - c
    m = np.abs(rel).max(axis=1)
    keep = m <= a / 2 + margin
    X, S = rel[keep], E[keep]
    # drop carboxylate groups (and their SBU fragments) that belong to the next cell: keep only atoms
    # whose bonded component reaches inside the cell
    out = np.abs(X).max(axis=1) > a / 2 + 0.05
    bonds = bonds_in(X, S)
    # connected components
    parent = list(range(len(S)))

    def find(i):
        """Representative of the set of i (union-find)."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in bonds:
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(len(S))])
    inside_roots = set(roots[~out])
    k2 = np.array([r in inside_roots for r in roots])
    return X[k2], S[k2], rcage, a, out[k2]


def _seg_line(p, q, col, lw, z, ls_on=True):
    """Straight line segment with a depth."""
    from matplotlib.lines import Line2D
    return (z, Line2D([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, solid_capstyle="butt"))


def irmof_cell(ax, X, S, rcage, a, outside, D=55.0, fog=0.62, scale_r=1.0, bond_w=0.16, out_fade=0.55,
               cell_color="#1F2A36", cell_lw=0.75, dash=0.9, gap=0.65, pad=0.5, sphere_alpha=(0.14, 0.07),
               show_h=True):
    """Unit cell of IRMOF-1 seen face-on along a cube axis in one-point perspective: ball-and-stick
    atoms (ZnO4 tetrahedra), the cage as a translucent sphere and the cell edges as dashed lines, all sorted
    by depth. Atoms beyond the cell faces are drawn lighter. Returns the projected positions."""
    R = rot(0, 0)
    Y = X @ R.T
    sc = D / (D - Y[:, 2])
    P = Y.copy()
    P[:, :2] *= sc[:, None]
    z = Y[:, 2]
    zr = a / 2 + 1.6
    u = (zr - z) / (2 * zr)
    t = np.clip((u - 0.25) / 0.6, 0, 1)
    fz = fog * t * t * (3 - 2 * t)
    fz = np.where(outside, np.maximum(fz, 0) + out_fade * (1 - fz), fz)
    keep = np.ones(len(S), bool) if show_h else (S != "H")
    items = []
    bonds = [(i, j) for i, j in bonds_in(X, S) if keep[i] and keep[j]]
    for i, j in bonds:
        mm = 0.5 * (P[i] + P[j])
        items += half_bond(P[i][:2], mm[:2], fogc(COL[S[i]], fz[i]), 0.5 * (P[i][2] + mm[2]) - 0.05, bond_w * sc[i])
        items += half_bond(mm[:2], P[j][:2], fogc(COL[S[j]], fz[j]), 0.5 * (P[j][2] + mm[2]) - 0.05, bond_w * sc[j])
    for i in np.where(keep)[0]:
        items += ball(P[i, 0], P[i, 1], RAD[S[i]] * scale_r * sc[i], fogc(COL[S[i]], fz[i]), P[i, 2])
    nbo = {}
    for i, j in bonds:
        if S[i] == "Zn" and S[j] == "O":
            nbo.setdefault(i, []).append(j)
        elif S[j] == "Zn" and S[i] == "O":
            nbo.setdefault(j, []).append(i)
    for i, o in nbo.items():
        if len(o) != 4:
            continue
        ff = float(fz[o].mean())
        alpha = max(0.18, 0.46 - 0.25 * min(1.0, ff / max(fog, 1e-9)))
        for f in combinations(o, 3):
            pts = P[list(f)]
            items.append((pts[:, 2].mean() + 0.02, Polygon(pts[:, :2], closed=True, fc=fogc(POLY, ff),
                                                           ec=fogc(POLY, 0.4 * ff), lw=0.3, alpha=alpha)))
    items += sphere((0.0, 0.0), rcage * D / D, 0.0, CAGE, a_rim=sphere_alpha[0], a_core=sphere_alpha[1])
    # cell edges, dashed, split into short pieces so that they interleave with the atoms by depth
    hh = a / 2
    corners = np.array(list(itertools.product((-hh, hh), repeat=3)))
    for i0, i1 in combinations(range(8), 2):
        d = corners[i1] - corners[i0]
        if np.count_nonzero(np.abs(d) > 1) != 1:
            continue
        L = np.linalg.norm(d)
        s = 0.0
        on = True
        while s < L - 1e-6:
            ln = dash if on else gap
            e = min(L, s + ln)
            if on:
                p3 = corners[i0] + d * (s / L)
                q3 = corners[i0] + d * (e / L)
                zz = 0.5 * (p3[2] + q3[2])
                p2 = p3[:2] * D / (D - p3[2])
                q2 = q3[:2] * D / (D - q3[2])
                uu = (zr - zz) / (2 * zr)
                tt = np.clip((uu - 0.25) / 0.6, 0, 1)
                ff = 0.75 * fog * tt * tt * (3 - 2 * tt)
                items.append(_seg_line(p2, q2, fogc(cell_color, ff), cell_lw, zz + 0.3))
            s = e
            on = not on
    items.sort(key=lambda t_: t_[0])
    for k, (_, art_) in enumerate(items):
        art_.set_zorder(1 + k * 1e-5)
        art_.set_clip_on(False)
        if hasattr(art_, "get_xydata"):
            ax.add_line(art_)
        else:
            ax.add_patch(art_)
    ext = hh * D / (D - hh) + pad
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal")
    ax.axis("off")
    return P, ext
