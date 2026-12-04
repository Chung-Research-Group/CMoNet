#!/usr/bin/env python3
"""Runs the unchanged rev2 figure scripts (figbuild/scripts/make_main.py, make_si.py, fig_roc_threshold.py) on a figbuild/
prepared by prep_figbuild_B.py, one figure at a time, so that a figure whose input is missing does not stop the others.

  cd <figbuild> && python -I run_figs_B.py <figure_data dir>

* make_main / make_si are imported as modules (their __main__ blocks are replaced by the per-figure calls listed in FIGS,
  which are the calls of those blocks). The functions themselves are not changed.
* figstyle.save is wrapped (in the imported module only) to record, before saving, every plotted point that lies outside the
  fixed axis limits of the rev2 scripts (-> <figure_data>/axis_range_check.csv). The figure is saved unchanged.
* Figure S8 variant on the stage B grid (FigureS8_fixed05): s8() of make_si run on the fixed 0.5 A grid, with the two
  hard-coded 30^3 items replaced (reshape to the 37^3 grid, plane chosen by the rule written next to k = 28); see NOTES.
* Figure S9: fig_roc_threshold.py (unchanged) via subprocess, inputs from prep_figbuild_B.py; numbers as make_s9.py with
  the score (predicted log10 K_H, hydrophilic if >= -3) in place of the probability.
Writes <figure_data>/figure_status.csv (figure, script, function, status, returned numbers / error)."""
import importlib
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, 'scripts')
FD = Path(sys.argv[1]); FD.mkdir(parents=True, exist_ok=True)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import figstyle  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402

RANGE = []
_cur = {'fig': None}


def checked_save(fig, name, outdir='figures'):
    for ai, ax in enumerate(fig.axes):
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        pts = []
        for c in ax.collections:
            if not isinstance(c, PathCollection):      # scatter points only (LineCollection offsets are (0, 0))
                continue
            try:
                o = np.asarray(c.get_offsets(), float)
                if o.ndim == 2 and len(o):
                    pts.append(o)
            except Exception:
                pass
        for ln in ax.get_lines():
            xd, yd = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if xd.size and xd.shape == yd.shape and ln.get_transform() == ax.transData:
                pts.append(np.c_[xd, yd])
        if not pts:
            continue
        P = np.concatenate(pts); P = P[np.isfinite(P).all(1)]
        if ax.get_xscale() == 'log' or ax.get_yscale() == 'log':
            pass
        out = (P[:, 0] < x0 - 1e-9) | (P[:, 0] > x1 + 1e-9) | (P[:, 1] < y0 - 1e-9) | (P[:, 1] > y1 + 1e-9)
        if out.any():
            RANGE.append(dict(figure=name, axes=ai, n_points=int(len(P)), n_outside=int(out.sum()),
                              xlim=f'{x0:.3g}..{x1:.3g}', ylim=f'{y0:.3g}..{y1:.3g}',
                              data_x=f'{P[:, 0].min():.3g}..{P[:, 0].max():.3g}', data_y=f'{P[:, 1].min():.3g}..{P[:, 1].max():.3g}'))
    figstyle.save(fig, name, outdir)


status = []


def run(figure, script, func, call):
    try:
        res = call()
        status.append(dict(figure=figure, script=script, function=func, status='ok', result=str(res)[:3000]))
        print(figure, 'ok', str(res)[:300])
    except Exception as e:
        status.append(dict(figure=figure, script=script, function=func, status='failed',
                           result=f'{type(e).__name__}: {e}'[:3000]))
        print(figure, 'FAILED', type(e).__name__, e); traceback.print_exc()


def load(modname):
    try:
        m = importlib.import_module(modname)
        m.save = checked_save
        return m
    except Exception as e:
        traceback.print_exc()
        return e


main = load('make_main')
si = load('make_si')


def fig(mod, fn, *a):
    def call():
        if isinstance(mod, Exception):
            raise RuntimeError(f'module import failed: {type(mod).__name__}: {mod}')
        return getattr(mod, fn)(*a)
    return call


run('Figure1', 'make_main.py', 'figure1', fig(main, 'figure1'))
run('Figure2', 'make_main.py', 'figure2', fig(main, 'figure2'))
run('Figure3', 'make_main.py', 'figure3', fig(main, 'figure3'))
run('Figure4', 'make_main.py', 'figure4', fig(main, 'figure4'))
run('FigureS1', 'make_si.py', 's1', fig(si, 's1'))
run('FigureS2', 'make_si.py', 's2', fig(si, 's2'))
run('FigureS3', 'make_si.py', 's3', fig(si, 's3'))
run('FigureS4', 'make_si.py', 's4', fig(si, 's4'))
run('FigureS5', 'make_si.py', 'cm_grid', fig(si, 'cm_grid', ["CMoNet (GCCA)", "CMoNet (Mean)", "CMoNet (Gate)", "PMTransformer",
                                                            "CGCNN", "MOFormer"], 3, "FigureS5"))
run('FigureS6', 'make_si.py', 'cm_grid', fig(si, 'cm_grid', ["CMoNet (GCCA)", "w/o volume", "w/o charge", "w/o grid", "Graph only",
                                                            "Graph only w/o charge", "w/o graph", "Grid only"], 3, "FigureS6"))
run('FigureS7', 'make_si.py', 's7', fig(si, 's7'))
run('FigureS8', 'make_si.py', 's8', fig(si, 's8'))


def s8_fixed05():
    """make_si.s8 source with only the grid shape and plane changed (30^3 -> n^3 of the stage B grid)."""
    import inspect
    if isinstance(si, Exception):
        raise RuntimeError('make_si import failed')
    G = np.load('data/irmof1/irmof1_grid_fixed05.npz')
    n = int(G['n'][0]); z = (G['phi'] - G['phi'].mean()) / G['phi'].std()
    share = [(np.abs(z.reshape(n, n, n)[:, :, k]) > 0.5).mean() for k in range(n)]
    kk = int(np.argmax(share))
    src = inspect.getsource(si.s8)
    src = (src.replace('def s8():', 'def s8_fixed05():')
              .replace('np.load("data/irmof1/irmof1_grid.npz")', 'np.load("data/irmof1/irmof1_grid_fixed05.npz")')
              .replace('k = 28', f'k = {kk}').replace('reshape(30, 30, 30)', f'reshape({n}, {n}, {n})')
              .replace('save(fig, "FigureS8")', 'save(fig, "FigureS8_fixed05")'))
    ns = dict(vars(si)); exec(src, ns)
    r = ns['s8_fixed05'](); r['grid'] = f'{n}^3 fixed 0.5 A (stage B), inaccessible points = 0 as stored'
    return r


run('FigureS8_fixed05', 'make_si.py (s8 with 2 grid-shape items changed)', 's8', s8_fixed05)


def s9():
    args = json.loads(Path('s9_models.json').read_text())
    cmd = [sys.executable, '-I', 'scripts/fig_roc_threshold.py', '--data', 'data/dataset/fig_data_slim.csv', '--out', 'figures/FigureS9']
    for a in args:
        cmd += ['--model', a]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (FD / 'FigureS9_stdout.txt').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    # numbers (make_s9.py definitions; score instead of p, operating point score >= -3)
    from sklearn.metrics import roc_auc_score, roc_curve
    P = pd.read_csv('s9_predictions.csv')
    edges = np.array([0, 0.25, 0.5, 1.0, 2.0, 9.0]); labels = ['<0.25', '0.25-0.5', '0.5-1', '1-2', '>2']
    rows, pts = [], []
    for m in ['CMoNet (GCCA)', 'PMTransformer', 'CGCNN', 'MOFormer']:
        x = P[P.model == m]
        if x.empty:
            continue
        u = x.groupby(['split', 'seed', 'group_id', 'y_true']).agg(p=('score', 'mean'), lk=('log10_KH', 'mean')).reset_index()
        mof = u.groupby(['split', 'group_id', 'y_true']).agg(p=('p', 'mean'), lk=('lk', 'mean')).reset_index()
        y, p = mof.y_true.values, mof.p.values; pred = p >= -3
        fpr, tpr, thr = roc_curve(y, p)
        pts.append(pd.DataFrame(dict(model=m, fpr=fpr, tpr=tpr, threshold_log10KH=thr)))
        b = np.digitize(np.abs(mof.lk.values + 3), edges) - 1
        r0 = dict(model=m, n_mof=len(mof), pooled_auc=roc_auc_score(y, p),
                  op_fpr=(pred & (y == 0)).sum() / (y == 0).sum(), op_tpr=(pred & (y == 1)).sum() / (y == 1).sum())
        for i, l in enumerate(labels):
            r0[f'err_{l}'] = (pred[b == i] != y[b == i]).mean(); r0[f'n_{l}'] = int((b == i).sum())
        rows.append(r0)
    pd.DataFrame(rows).round(4).to_csv(FD / 'FigureS9_numbers.csv', index=False)
    pd.concat(pts).to_csv(FD / 'FigureS9_roc_points.csv', index=False, float_format='%.6g')
    return pd.DataFrame(rows).round(3).to_dict('records')


if Path('s9_models.json').exists():
    run('FigureS9', 'fig_roc_threshold.py (+ make_s9.py numbers)', 'main', s9)
else:
    status.append(dict(figure='FigureS9', script='fig_roc_threshold.py', function='main', status='failed',
                       result='no R13 predictions (s9_models.json missing)'))
pd.DataFrame(status).to_csv(FD / 'figure_status.csv', index=False)
pd.DataFrame(RANGE, columns=['figure', 'axes', 'n_points', 'n_outside', 'xlim', 'ylim', 'data_x', 'data_y']).to_csv(
    FD / 'axis_range_check.csv', index=False)
print('status ->', FD / 'figure_status.csv')
