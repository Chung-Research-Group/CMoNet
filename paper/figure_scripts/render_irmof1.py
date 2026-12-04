"""Render IRMOF-1 (conventional cubic cell) and a slice of its standardized Ewald potential.

Input: data/irmof1/irmof1_grid.npz (CoRE CIF of IRMOF-1 with PACMAN charges; potential from a
re-implementation of generate_grids.py with the paper settings: 30^3 points, alpha 0.25, +-1 images,
0.75 A clamp). Output: PNGs used in Scheme 1, the TOC graphic and Figure S8.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap

D = np.load("data/irmof1/irmof1_grid.npz")
lat, frac, q, el = D["lat"], D["frac"], D["q"], D["el"]

# conventional cubic cell from the rhombohedral (fcc) primitive cell
a1, a2, a3 = lat
C = np.array([-a1 + a2 + a3, a1 - a2 + a3, a1 + a2 - a3])
cart = []
for i in range(-2, 3):
    for j in range(-2, 3):
        for k in range(-2, 3):
            cart.append((frac + np.array([i, j, k])) @ lat)
cart = np.concatenate(cart)
elx = np.tile(el, 125); qx = np.tile(q, 125)
fc = cart @ np.linalg.inv(C)
keep = np.all((fc >= -1e-3) & (fc < 1 - 1e-3), axis=1)
P, E_, Q = fc[keep] @ C, elx[keep], qx[keep]
print("atoms in cubic cell:", len(P), dict(zip(*np.unique(E_, return_counts=True))))

COL = {"Zn": "#7D80B0", "O": "#E0473C", "C": "#8A8A8A", "H": "#F2F2F2"}
RAD = {"Zn": 0.62, "O": 0.42, "C": 0.40, "H": 0.24}
BOND = {("C", "C"): 1.6, ("C", "O"): 1.45, ("C", "H"): 1.2, ("O", "Zn"): 2.15}


def rot(ax_deg, ay_deg):
    a, b = np.radians(ax_deg), np.radians(ay_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return Rx @ Ry


def render(fname, mode="element", view=(-22, 32), size_px=1400, scale=1.0, cell=True):
    Rm = rot(*view)
    ctr = P.mean(0) if not cell else C.sum(0) / 2
    X = (P - ctr) @ Rm.T
    cmap = LinearSegmentedColormap.from_list("q", ["#2E6DB4", "#F4F4F4", "#C0392B"])  # negative blue, positive red (as phi)
    if mode == "charge":
        qs = np.clip(Q / 1.0, -1, 1)
        cols = [cmap((v + 1) / 2) for v in qs]
    else:
        cols = [COL[e] for e in E_]
    fig = plt.figure(figsize=(size_px / 200, size_px / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")
    # bonds
    n = len(P)
    dist = np.linalg.norm(P[:, None] - P[None], axis=2)
    segs = []
    for i in range(n):
        for j in range(i + 1, n):
            key = tuple(sorted((E_[i], E_[j])))
            if key in BOND and dist[i, j] < BOND[key]:
                segs.append((i, j))
    items = []
    for i, j in segs:
        mid = (X[i] + X[j]) / 2
        items.append((min(X[i, 2], X[j, 2]) - 0.01, "b", i, j, mid))
    for i in range(n):
        items.append((X[i, 2], "a", i, None, None))
    items.sort(key=lambda t: t[0])
    for z, kind, i, j, mid in items:
        if kind == "b":
            for a, end in ((i, mid), (j, mid)):
                ax.plot([X[a, 0], end[0]], [X[a, 1], end[1]], color=cols[a], lw=1.6 * scale,
                        solid_capstyle="round", zorder=1, alpha=0.95)
                ax.plot([X[a, 0], end[0]], [X[a, 1], end[1]], color="#444444", lw=2.3 * scale,
                        solid_capstyle="round", zorder=0.9, alpha=0.35)
        else:
            r = RAD[E_[i]] * scale
            ax.add_patch(Circle(X[i, :2], r, fc=cols[i], ec="#333333", lw=0.35, zorder=2))
            ax.add_patch(Circle(X[i, :2] + np.array([-0.28, 0.28]) * r, 0.38 * r, fc="white",
                                ec="none", alpha=0.45, zorder=2.1))
    if cell:
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ C
        Xc = (corners - ctr) @ Rm.T
        for a in range(8):
            for b in range(a + 1, 8):
                if np.sum(np.abs(np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])[a]
                                 - np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])[b])) == 1:
                    ax.plot(Xc[[a, b], 0], Xc[[a, b], 1], color="#6B7A8C", lw=0.8, zorder=0.5)
    lim = np.abs(X[:, :2]).max() + 1.0
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    fig.savefig(fname, transparent=True)
    plt.close(fig)


def slice_png(fname, k=None, size_px=900):
    phi = D["phi"].reshape(30, 30, 30)
    z = (phi - phi.mean()) / phi.std()
    if k is None:
        k = int(np.argmax([z[:, :, kk].std() for kk in range(30)]))
    fig = plt.figure(figsize=(size_px / 200, size_px / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(np.clip(z[:, :, k].T, -3, 3), cmap="RdBu_r", vmin=-3, vmax=3, origin="lower",
              interpolation="nearest")
    fig.savefig(fname)
    plt.close(fig)
    return k


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "figures/assets"
    import os
    os.makedirs(out, exist_ok=True)
    render(f"{out}/irmof1_element.png", "element")
    render(f"{out}/irmof1_charge.png", "charge")
    print("slice k =", slice_png(f"{out}/irmof1_phi_slice.png"))


def render_cage(fname, mode="element", view=(-24, 36), size_px=1400, margin=3.3):
    """One cubic cage of IRMOF-1 with complete Zn4O clusters at its eight corners."""
    Cu = C / np.linalg.norm(C, axis=1)[:, None]
    allc = []
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in range(-3, 4):
                allc.append((frac + np.array([i, j, k])) @ lat)
    allc = np.concatenate(allc) @ Cu.T                 # coordinates in the cube frame
    els = np.tile(el, 343); qs = np.tile(q, 343)
    zn = allc[els == "Zn"]; ox = np.where(els == "O")[0]
    centers = [allc[i] for i in ox if (np.linalg.norm(zn - allc[i], axis=1) < 2.1).sum() == 4]
    centers = np.array(centers)
    o = centers[np.argmin(np.linalg.norm(centers, axis=1))]
    h = np.linalg.norm(C[0]) / 2
    rel = allc - o
    sel = np.all((rel > -margin) & (rel < h + margin), axis=1)
    Pc, Ec, Qc = rel[sel] - h / 2, els[sel], qs[sel]
    global P, E_, Q
    P0, E0, Q0 = P, E_, Q
    P, E_, Q = Pc, Ec, Qc
    try:
        render(fname, mode, view=view, size_px=size_px, cell=False)
    finally:
        P, E_, Q = P0, E0, Q0
    return len(Pc)
