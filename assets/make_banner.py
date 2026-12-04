"""CMoNet banner: charged graph over a potential field (left), field grid with arrows (right), title in the middle."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe

for f in fm.findSystemFonts():
    if 'Inter' in f:
        fm.fontManager.addfont(f)
BOLD = fm.FontProperties(family='Inter', weight='black')
REG = fm.FontProperties(family='Inter', weight='medium')

W, H = 16.0, 4.0
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
cmap = LinearSegmentedColormap.from_list('rb', ['#1f5fa8', '#9cc3e3', '#f7f7f7', '#f0a58c', '#b01f2e'])
NAVY = '#1e2a47'

# rounded frame used as clip
frame = FancyBboxPatch((0.08, 0.08), W - 0.16, H - 0.16, boxstyle='round,pad=0,rounding_size=0.35',
                       fc='white', ec='none', zorder=0)
ax.add_patch(frame)

# left: potential field of point charges, fading to white toward the centre
atoms = [(1.6, 2.4, -1), (2.4, 1.7, +1.6), (3.3, 2.3, -1), (2.6, 0.95, -1), (0.65, 1.45, +0.0001), (1.85, 3.45, +0.0001),
         (3.65, 3.35, +0.0001), (4.0, 1.55, +0.0001), (1.35, 0.75, +0.0001)]
xs, ys = np.meshgrid(np.linspace(0, 6.5, 650), np.linspace(0, H, 400))
phi = np.zeros_like(xs)
for x, y, q in atoms:
    if q:
        phi += q / np.sqrt((xs - x) ** 2 + (ys - y) ** 2 + 0.35)
phi = phi - np.median(phi)
phi = np.tanh(1.1 * phi)
fade = np.clip(1 - (xs - 3.0) / 3.5, 0, 1) ** 1.5
rgba = cmap((phi + 1) / 2)
rgba[..., 3] = 0.75 * fade
im = ax.imshow(rgba, extent=(0, 6.5, 0, H), origin='lower', zorder=1)
im.set_clip_path(frame)

bonds = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (2, 7), (3, 8), (4, 8)]
for i, j in bonds:
    ax.plot([atoms[i][0], atoms[j][0]], [atoms[i][1], atoms[j][1]], color=NAVY, lw=3.2, zorder=2,
            solid_capstyle='round')
for x, y, q in atoms:
    if abs(q) < 0.01:
        ax.add_patch(Circle((x, y), 0.13, fc='white', ec=NAVY, lw=2.6, zorder=3))
    else:
        c = '#d42a3a' if q > 0 else '#2f6fcf'
        ax.add_patch(Circle((x, y), 0.25, fc=c, ec='white', lw=2.8, zorder=3))
        ax.plot([x - 0.11, x + 0.11], [y, y], color='white', lw=3.2, zorder=4, solid_capstyle='round')
        if q > 0:
            ax.plot([x, x], [y - 0.11, y + 0.11], color='white', lw=3.2, zorder=4, solid_capstyle='round')

# right: grid of potential cells with field arrows near a charge pair
x0, nx, ny, s = 9.6, 10, 7, 0.52
gx = x0 + (np.arange(nx) + 0.5) * s
gy = 0.2 + (np.arange(ny) + 0.5) * s
cx = [(x0 + 4.5 * s, 0.2 + 3.2 * s, -1), (x0 + 6.8 * s, 0.2 + 4.0 * s, +1), (x0 + 3.0 * s, 0.2 + 5.8 * s, +0.6),
      (x0 + 8.6 * s, 0.2 + 1.4 * s, -0.7)]
for i, X in enumerate(gx):
    for j, Y in enumerate(gy):
        v = sum(q / np.sqrt((X - a) ** 2 + (Y - b) ** 2 + 0.25) for a, b, q in cx)
        v = np.tanh(1.5 * v)
        alpha = float(np.clip((X - x0) / 1.8, 0.15, 1.0))
        r = Rectangle((X - s / 2 + 0.025, Y - s / 2 + 0.025), s - 0.05, s - 0.05, fc=cmap((v + 1) / 2),
                      ec='white', lw=1.2, alpha=alpha, zorder=1)
        r.set_clip_path(frame); ax.add_patch(r)
        Ex = Ey = 0.0
        for a, b, q in cx:
            d2 = (X - a) ** 2 + (Y - b) ** 2 + 0.25
            Ex += q * (X - a) / d2 ** 1.5; Ey += q * (Y - b) / d2 ** 1.5
        mag = np.hypot(Ex, Ey)
        if mag > 0.9 and X > x0 + 2 * s:
            L = 0.17
            ax.annotate('', xy=(X + L * Ex / mag, Y + L * Ey / mag), xytext=(X - L * Ex / mag, Y - L * Ey / mag),
                        arrowprops=dict(arrowstyle='-|>', color='white' if abs(v) > 0.55 else NAVY, lw=1.6,
                                        mutation_scale=9), zorder=3)

# title
halo = [pe.withStroke(linewidth=14, foreground='white')]
ax.text(W / 2 + 0.15, 2.3, 'CMoNet', fontproperties=BOLD, fontsize=118, color=NAVY, ha='center', va='center',
        zorder=6, path_effects=halo)
ax.text(W / 2 + 0.15, 0.78, 'Charge-aware Multi-modal neural Network', fontproperties=REG, fontsize=25, color=NAVY,
        ha='center', va='center', zorder=6, path_effects=[pe.withStroke(linewidth=8, foreground='white')])

ax.add_patch(FancyBboxPatch((0.08, 0.08), W - 0.16, H - 0.16, boxstyle='round,pad=0,rounding_size=0.35',
                            fc='none', ec=NAVY, lw=4, zorder=7))
fig.savefig('CMoNet_banner.png', dpi=300, transparent=True)
