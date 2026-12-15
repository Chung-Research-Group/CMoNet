#!/usr/bin/env python3
"""Draw all figures of the paper in a build folder prepared by prepare_inputs.py and copy them, with their input data,
to the paper folder.

  python -I make_figures.py <build dir> <paper dir>

Main text: Figure 1 (make_fig1.py), Figures 2 and 3 (prefilter_curves.py, make_figs23.py), Figure 4 (make_fig4.py),
Scheme 1 (make_scheme.py), TOC graphic (make_toc.py). Supporting Information: Figure S2 (fig_roc_threshold.py) and
Figures S1, S3-S8 (make_si.py). Writes <paper>/figures/<name>.pdf and .png and <paper>/figure_data/<name>/ with the
input files of each figure; a figure whose script fails is reported and the others are still drawn.
"""
import shutil
import subprocess
import sys
from pathlib import Path

B, P = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
PY = [sys.executable, '-I']
INPUTS = {   # figure -> input files in <build>/data
    'Figure1': ['dataset/fig_data_slim.csv', 'groups.csv', 'umap_coordinates.csv', 'umap_stats.json'],
    'Figure2': ['grouped_cv_per_run.csv', 'common_set_auc.csv', 'prefilter_curves_both.csv', 'prefilter_per_split_both.csv'],
    'Figure3': ['grouped_cv_per_run.csv', 'charge_routes_split_auc.csv'],
    'Figure4': ['leakage_material.json', 'leakage_delta_ci.csv', 'leakage_lookup.csv'],
    'Scheme1': ['irmof1_grid.npz'],
    'TOC': ['irmof1_grid.npz'],
    'FigureS1': ['dataset/fig_data_slim.csv', 'groups.csv'] + [f'splits/split_fold{k}.json' for k in range(5)],
    'FigureS2': ['dataset/fig_data_slim.csv', 'test_predictions.csv'],
    'FigureS3': ['dataset/fig_data_slim.csv', 'groups.csv'],
    'FigureS4': ['dataset/fig1_data.csv', 'dataset/fig_data_slim.csv', 'groups.csv'],
    'FigureS5': ['confusion_counts.csv'],
    'FigureS6': ['confusion_counts.csv'],
    'FigureS7': ['irmof1_grid.npz'],
    'FigureS8': ['grouped_cv_per_run.csv', 'ungrouped_material_runs.csv'],
}
SCRIPT = {'Figure1': 'make_fig1.py', 'Figure2': 'make_figs23.py', 'Figure3': 'make_figs23.py', 'Figure4': 'make_fig4.py',
          'Scheme1': 'make_scheme.py, cmonet_art.py', 'TOC': 'make_toc.py, make_scheme.py, cmonet_art.py',
          'FigureS2': 'fig_roc_threshold.py'}
failed = []


def run(name, cmd):
    """Run one figure script in the build folder; record a failure instead of stopping."""
    r = subprocess.run(cmd, cwd=B, capture_output=True, text=True)
    (B / f'log_{name}.txt').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        failed.append(name)
        print(f'{name}: FAILED (see {B}/log_{name}.txt)')
    else:
        print(f'{name}: ok')


run('prefilter_curves', PY + ['scripts/prefilter_curves.py', 'data', 'data'])
run('figure1', PY + ['scripts/make_fig1.py', 'figures'])
run('figures2_3', PY + ['scripts/make_figs23.py', 'figures'])
run('figure4', PY + ['scripts/make_fig4.py', 'figures'])
run('scheme1', PY + ['scripts/make_scheme.py', 'figures'])
run('toc', PY + ['scripts/make_toc.py', 'figures'])
run('figureS2', PY + ['scripts/fig_roc_threshold.py', '--data', 'data/dataset/fig_data_slim.csv',
                      '--pred', 'data/test_predictions.csv', '--out', 'figures/FigureS2'])
run('figuresS1_S3-S8', PY + ['scripts/make_si.py'])

out, fd = P / 'figures', P / 'figure_data'
for d in (out, fd):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
for f in sorted((B / 'figures').glob('*')):
    shutil.copy(f, out / f.name)
for fig, files in INPUTS.items():
    d = fd / fig
    d.mkdir()
    for f in files:
        if (B / 'data' / f).exists():
            shutil.copy(B / 'data' / f, d / Path(f).name)
    names = ', '.join(f'`{Path(f).name}`' for f in files)
    (d / 'README.md').write_text(f'# {fig}\n\nScript: `paper/figure_scripts/{SCRIPT.get(fig, "make_si.py")}`. '
                                 f'Input files (copied here): {names}. Built by `bash paper/build.sh`.\n')
print('figures ->', out, '| failed:', failed or 'none')
sys.exit(1 if failed else 0)
