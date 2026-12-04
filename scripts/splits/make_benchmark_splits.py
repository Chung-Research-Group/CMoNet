#!/usr/bin/env python3
"""Per-fold split files for PMTransformer and MOFormer.
PMT      splits/pmt/fold{k}/{train,val,test}_hydrophobicity.json + {train,val,test}/ relative links to ../../total
MOFormer splits/moformer/fold{k}/{train,val,test,id_map}.csv, written by the unmodified prepare_moformer_data.py
Preprocessing itself (PMT total/, MOFid strings) is not repeated: it does not depend on the split.
Usage: make_benchmark_splits.py splits_dir   (e.g. data/splits/rebuild/group after make_folds.py). Run on a clean dir: stale fold links are not removed."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import json, os, subprocess, sys
from pathlib import Path
PKG = legacy('MEFNet_package')
LAB = PKG / 'data/dataset/labels_KH_Label_binary.csv'
TOTAL = PKG / 'data/benchmark/pmt_prepared/total'
SRC = PKG / 'data/dataset/ASR_data_without_error_unlabeled_OMS.csv'
PREP = PKG / 'code/5_benchmarks/moformer/prepare_moformer_data.py'
SUF = ('.cif', '.graphdata', '.grid', '.griddata16')
labels = {l.split(',')[0]: int(l.split(',')[1]) for l in LAB.read_text().split()[1:]}
ok = {p.stem for p in TOTAL.glob('*.griddata16') if all(p.with_suffix(s).exists() for s in SUF)}

def pmt_json(split, name):
    return json.dumps({m: labels[m] for m in split[name] if m in ok})

if __name__ == '__main__':
    SP = Path(sys.argv[1]).resolve()
    pm = SP / 'pmt'; pm.mkdir(parents=True, exist_ok=True)
    t = pm / 'total'
    if not t.is_symlink():
        t.symlink_to(os.path.relpath(TOTAL, pm))
    for k in range(5):
        sf = SP / f'split_fold{k}.json'; split = json.loads(sf.read_text())
        d = pm / f'fold{k}'
        for name in ('train', 'val', 'test'):
            (d / name).mkdir(parents=True, exist_ok=True)
            (d / f'{name}_hydrophobicity.json').write_text(pmt_json(split, name))
            for m in split[name]:
                if m in ok:
                    for s in SUF:
                        link = d / name / f'{m}{s}'
                        if not link.is_symlink():
                            link.symlink_to(f'../../total/{m}{s}')
        r = subprocess.run([sys.executable, str(PREP),
                            '--source', str(SRC), '--label_file', str(LAB), '--split_file', str(sf),
                            '--outdir', str(SP / f'moformer/fold{k}')],
                           capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        assert r.returncode == 0, r.stdout + r.stderr
        print('fold', k, 'done')
