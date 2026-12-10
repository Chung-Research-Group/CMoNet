"""Small CMoNet mark for the web app: the charged graph of the README banner (assets/make_banner.py), simplified."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

NAVY = '#1e2a47'
atoms = [(1.6, 2.4, -1), (2.4, 1.7, +1), (3.3, 2.3, -1), (2.6, 0.95, -1), (0.9, 1.3, 0), (1.85, 3.3, 0), (3.65, 3.2, 0)]
bonds = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (2, 6), (3, 4)]
fig = plt.figure(figsize=(2, 2), dpi=256)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0.45, 4.1); ax.set_ylim(0.5, 3.75); ax.axis('off'); ax.set_aspect('equal')
for i, j in bonds:
    ax.plot([atoms[i][0], atoms[j][0]], [atoms[i][1], atoms[j][1]], color=NAVY, lw=7, solid_capstyle='round', zorder=1)
for x, y, q in atoms:
    if q == 0:
        ax.add_patch(Circle((x, y), 0.17, fc='white', ec=NAVY, lw=5, zorder=2))
    else:
        ax.add_patch(Circle((x, y), 0.36, fc='#d42a3a' if q > 0 else '#2f6fcf', ec='white', lw=4, zorder=2))
        ax.plot([x - 0.16, x + 0.16], [y, y], color='white', lw=6, solid_capstyle='round', zorder=3)
        if q > 0:
            ax.plot([x, x], [y - 0.16, y + 0.16], color='white', lw=6, solid_capstyle='round', zorder=3)
fig.savefig('icon.png', transparent=True)
