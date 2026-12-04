#!/usr/bin/env python3
"""Copies the figures built in <figbuild>/figures to <out>/ (Figure2.pdf/png, ...), and for each figure the script(s) and
the input files it reads to <out>/figure_data/<Figure>/ (README.md there lists them). Also writes the side-by-side
comparison PNGs rev2 vs stage B (<out>/compare/, as figures_v3/make_compare.py: pdftoppm 200 dpi).

  python -I collect_figs_B.py <figbuild> <out figures dir>"""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

FB, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
FD = OUT / 'figure_data'
REV2 = legacy('revision/stageB_final_gcca') / '_rev2_src/figures'
INPUTS = {   # figure -> (scripts, inputs relative to figbuild)
    'Figure1': (['make_main.py', 'figstyle.py'], ['data/dataset/fig_data_slim.csv', 'data/splits/split_assignment_new.csv']),
    'Figure2': (['make_main.py', 'figstyle.py'], ['data/nested_per_run.csv', 'data/common_set_auc.csv', 'data/confusion_counts.csv']),
    'Figure3': (['make_main.py', 'figstyle.py'], ['data/nested_per_run.csv']),
    'Figure4': (['make_main.py', 'figstyle.py'], ['data/leakage_material.json', 'data/leakage_pooled_auc.csv']),
    'FigureS1': (['make_si.py', 'figstyle.py'], ['data/dataset/fig_data_slim.csv', 'data/splits/split_assignment_new.csv']
                 + [f'data/splits/group/split_fold{k}.json' for k in range(5)]),
    'FigureS2': (['make_si.py', 'figstyle.py'], ['data/umap_coordinates.csv', 'umap_stats.json']),
    'FigureS3': (['make_si.py', 'figstyle.py'], ['data/dataset/fig_data_slim.csv', 'data/splits/split_assignment_new.csv']),
    'FigureS4': (['make_si.py', 'figstyle.py'], ['data/dataset/fig1_data.csv', 'data/dataset/fig_data_slim.csv',
                                                 'data/splits/split_assignment_new.csv']),
    'FigureS5': (['make_si.py', 'figstyle.py'], ['data/confusion_counts.csv']),
    'FigureS6': (['make_si.py', 'figstyle.py'], ['data/confusion_counts.csv']),
    'FigureS7': (['make_si.py', 'figstyle.py'], ['data/nested_per_run.csv', 'data/ungrouped_material_runs.csv']),
    'FigureS8': (['make_si.py', 'figstyle.py'], ['data/irmof1/irmof1_grid.npz']),
    'FigureS8_fixed05': (['make_si.py', 'figstyle.py'], ['data/irmof1/irmof1_grid_fixed05.npz']),
    'FigureS9': (['fig_roc_threshold.py', 'figstyle.py'], ['s9_predictions.csv']),
}
if OUT.exists():
    for p in OUT.iterdir():
        if p.name != 'figure_data':
            shutil.rmtree(p) if p.is_dir() else p.unlink()
OUT.mkdir(parents=True, exist_ok=True); FD.mkdir(exist_ok=True)
for f in sorted((FB / 'figures').glob('*')):
    shutil.copy(f, OUT / f.name)
shutil.copytree(FB / 'scripts', FD / 'scripts', dirs_exist_ok=True)
st = pd.read_csv(FD / 'figure_status.csv').set_index('figure')
for fig, (scr, inp) in INPUTS.items():
    d = FD / fig
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    have = []
    for i in inp:
        src = FB / i
        if src.exists():
            shutil.copy(src, d / Path(i).name); have.append(Path(i).name)
    if fig == 'FigureS9' and (FB / 's9_input').exists():
        shutil.make_archive(str(d / 's9_input'), 'gztar', FB, 's9_input')
    s = st.loc[fig] if fig in st.index else None
    (d / 'README.md').write_text(
        f'# {fig}\n\n- script: `figure_data/scripts/{scr[0]}` (rev2 script, unchanged; style `figstyle.py`), function '
        f'`{s.function if s is not None else "?"}`; run by `stageB_final/scripts/run_figs_B.py`\n'
        f'- status: {s.status if s is not None else "not run"}\n- result / error: `{s.result if s is not None else ""}`\n'
        f'- inputs (copied here): {", ".join(have) if have else "none"}\n'
        f'- missing inputs: {", ".join(Path(i).name for i in inp if Path(i).name not in have) or "none"}\n')
# rev2 vs stage B pictures
cmp = OUT / 'compare'; cmp.mkdir(exist_ok=True); tmp = Path(tempfile.mkdtemp())
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    for pdf in sorted(OUT.glob('Figure*.pdf')):
        r2 = REV2 / pdf.name.replace('_fixed05', '')
        if not r2.exists():
            continue
        ims = []
        for tag, f in (('a', r2), ('b', pdf)):
            subprocess.run(['pdftoppm', '-r', '200', '-png', '-singlefile', str(f), str(tmp / f'{tag}_{pdf.stem}')], check=True)
            ims.append(mpimg.imread(tmp / f'{tag}_{pdf.stem}.png'))
        a, b = ims
        fig, ax = plt.subplots(1, 2, figsize=((a.shape[1] + b.shape[1]) / 200 + 0.4, max(a.shape[0], b.shape[0]) / 200 + 0.4),
                               gridspec_kw=dict(width_ratios=[a.shape[1], b.shape[1]]))
        for x, im, t in zip(ax, (a, b), ('rev2 (classification, 2,611)', 'stage B (log10 K_H regression, 2,674)')):
            x.imshow(im); x.set_title(f'{pdf.stem}: {t}', fontsize=9); x.axis('off')
        fig.tight_layout(); fig.savefig(cmp / f'{pdf.stem}_rev2_vs_stageB.png', dpi=110); plt.close(fig)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print('figures ->', OUT, sorted(p.name for p in OUT.glob('*.pdf')))
