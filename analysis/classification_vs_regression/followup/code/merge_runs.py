#!/usr/bin/env python3
"""followup/runs_merged/<run> -> symlink to followup/runs/<run> if that run finished (results.json), else instr35/runs/<run>.
Writes followup/runs_merged_sources.tsv."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
F = legacy('revision/stageB_final_gcca/instr35/followup'); H = F.parent; M = F / 'runs_merged'; M.mkdir(exist_ok=True)
rows = []
names = {d.name for d in (H / 'runs').iterdir() if '.oom_' not in d.name} | {d.name for d in (F / 'runs').iterdir() if '.oom_' not in d.name}
for n in sorted(names):
    src = F / 'runs' / n if (F / 'runs' / n / 'results.json').exists() else H / 'runs' / n
    l = M / n
    if l.is_symlink():
        l.unlink()
    l.symlink_to(src); rows.append(f'{n}\t{"followup" if src.parent == F / "runs" else "instr35"}\t{src}')
(F / 'runs_merged_sources.tsv').write_text('run\tsource\tpath\n' + '\n'.join(rows) + '\n')
print(sum('\tfollowup\t' in r for r in rows), 'follow-up runs;', len(rows), 'total')
