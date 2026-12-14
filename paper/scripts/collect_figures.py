#!/usr/bin/env python3
"""Copy the figures built in <figbuild>/figures to <out>/ and, for each figure, its script(s) and input files to
<out>/figure_data/<Figure>/ (a README.md there lists them).

  python -I collect_figures.py <figbuild> <out figures dir>"""
import shutil
import sys
from pathlib import Path

import pandas as pd

FB, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
FD = OUT / 'figure_data'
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
        f'# {fig}\n\n- script: `figure_data/scripts/{scr[0]}` (style `figstyle.py`), function '
        f'`{s.function if s is not None else "?"}`; run by `paper/scripts/run_figures.py`\n'
        f'- status: {s.status if s is not None else "not run"}\n- result / error: `{s.result if s is not None else ""}`\n'
        f'- inputs (copied here): {", ".join(have) if have else "none"}\n'
        f'- missing inputs: {", ".join(Path(i).name for i in inp if Path(i).name not in have) or "none"}\n')
print('figures ->', OUT, sorted(p.name for p in OUT.glob('*.pdf')))
