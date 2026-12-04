r"""Font helper for panel letters (a, b, c, ...).

Reference: Scheme 1 (1_Figures/Scheme_1.pptx), panel letters Arial Bold 28 pt; the scheme is
exported at 150 dpi (1391 px = 9.273 in) and shown 5.097 in wide in the manuscript, so the
letters appear at 28 x 5.097 / 9.273 = 15.39 pt on the page. `letter_size(canvas_w, shown_w)`
returns the point size that gives the same printed size for a figure of width `canvas_w` inches
shown `shown_w` inches wide in the manuscript.

The font file is looked up next to this script first (copy C:\Windows\Fonts\arialbd.ttf
here), then in the usual system folders. If Arial Bold is not found the script stops, because a
substitute font would not match Scheme 1. Setting ALLOW_LIBERATION=1 permits Liberation Sans Bold,
which has the same advance widths as Arial Bold but slightly different glyph shapes."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import glob
import os
import subprocess

from matplotlib.font_manager import FontProperties

_NAMES = ("arialbd.ttf", "arial_bold.ttf", "arial bold.ttf", "arial-bold.ttf")


def _find(path=None):
    if path and os.path.isfile(path):
        return path
    here = str(legacy('revision/stageB_final_gcca/_cache/umap/afa080bc98c276bc/code'))
    pats = [os.path.join(here, "*"), "C:/Windows/Fonts/*", os.path.expanduser("~/.fonts/**/*"),
            os.path.expanduser("~/.local/share/fonts/**/*"), "/usr/share/fonts/**/*",
            "/usr/local/share/fonts/**/*", "/Library/Fonts/*", "/System/Library/Fonts/**/*"]
    for pat in pats:
        for f in glob.glob(pat, recursive=True):
            if os.path.basename(f).lower() in _NAMES:
                return f
    try:
        out = subprocess.run(["fc-list", ":", "file", "family", "style"],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            low = line.lower()
            if "arial" in low and "bold" in low and not any(
                    k in low for k in ("italic", "narrow", "black", "rounded")):
                return line.split(":")[0].strip()
        if os.environ.get("ALLOW_LIBERATION"):
            for line in out.splitlines():
                low = line.lower()
                if "liberation sans" in low and "style=bold" in low and "italic" not in low:
                    return line.split(":")[0].strip()
    except FileNotFoundError:
        pass
    return None


SCHEME1_PT = 28.0 * 5.0974 / (1391 / 150)   # printed size of the Scheme 1 letters, 15.39 pt


def letter_size(canvas_w, shown_w):
    """Point size giving the Scheme 1 printed letter size for this figure."""
    return SCHEME1_PT * canvas_w / shown_w


def letter_font(size, path=None, allow_substitute=False):
    """FontProperties for panel letters (Arial Bold)."""
    f = _find(path)
    allow_substitute = allow_substitute or bool(os.environ.get("ALLOW_LIBERATION"))
    if f is None or "liberation" in f.lower():
        if not allow_substitute:
            raise SystemExit("Arial Bold (arialbd.ttf) not found: copy C:\\Windows\\Fonts\\arialbd.ttf "
                             "next to panel_font.py")
        f = f
    print(f"panel letter font: {f}  size {size:.2f} pt")
    return FontProperties(fname=f, size=size) if f else FontProperties(family="DejaVu Sans", weight="bold", size=size)


def place_letters(fig, axes, letters, fp, columns=None):
    """Panel-letter rule: the top of each letter is level with the top of its axes frame and
    its left edge is level with the left edge of the panel (y-axis label or tick labels).
    `columns` (optional, one key per panel) groups panels that are stacked in the same column;
    their letters share the leftmost of their panel edges so that they line up vertically.
    Call after the layout is final; positions are measured with the figure renderer."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    lefts = [ax.get_tightbbox(r).x0 for ax in axes]
    if columns is not None:
        col_left = {}
        for c, x in zip(columns, lefts):
            col_left[c] = min(x, col_left.get(c, x))
        lefts = [col_left[c] for c in columns]
    for ax, ch, left in zip(axes, letters, lefts):
        top = ax.get_window_extent(r).y1
        x, y = inv.transform((left, top))
        fig.text(x, y, ch, ha="left", va="top", fontproperties=fp)
