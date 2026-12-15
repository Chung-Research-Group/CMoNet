#!/usr/bin/env python3
"""Step 6. Grouped 5-fold splits (70:10:20): no duplicate group is shared by training, validation and test.

StratifiedGroupKFold (labels = structure labels, groups = step 5 group_id, shuffle, seed 42): each of the 5 folds is the
test set once; of the remaining structures, the first of 8 StratifiedGroupKFold pieces (same seed) is the validation set.

  python scripts/dataset/step6_splits.py --groups work/groups.csv --outdir work/splits

Writes split_fold{0..4}.json (train, val, test ids; input of scripts/train.py --split_file).
The folds of the paper (data/splits/split_group/cv5_folds) were made with this rule before the data set reached its
final 2,674 structures and then extended (structures added later joined the fold of their duplicate group, or a fold
chosen to keep the class balance); run on the final data set, this script gives folds with the same rules but a
different assignment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main():
    """Grouped, class-stratified 5-fold splits with a validation set."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--groups', required=True, help='step 5 output (coreid, group_id, KH_Label_binary)')
    p.add_argument('--label_col', default='KH_Label_binary')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', required=True)
    a = p.parse_args()
    g = pd.read_csv(a.groups)
    ids, y, grp = g.coreid.to_numpy(), g[a.label_col].astype(int).to_numpy(), g.group_id.to_numpy()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
    for k, (rest, test) in enumerate(outer.split(np.zeros(len(y)), y, groups=grp)):
        inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=a.seed)
        tr, va = next(inner.split(np.zeros(len(rest)), y[rest], groups=grp[rest]))
        s = {'train': ids[rest[tr]].tolist(), 'val': ids[rest[va]].tolist(), 'test': ids[test].tolist()}
        sets = {n: set(grp[np.isin(ids, v)]) for n, v in s.items()}
        assert not (sets['train'] & sets['val'] or sets['train'] & sets['test'] or sets['val'] & sets['test'])
        meta = dict(fold=k, n_folds=5, seed=a.seed, group_file=str(a.groups),
                    ratio='70:10:20 (5-fold test; 1/8 of the rest as validation)',
                    counts={n: len(v) for n, v in s.items()},
                    hydrophilic_share={n: round(float(y[np.isin(ids, v)].mean()), 4) for n, v in s.items()})
        (out / f'split_fold{k}.json').write_text(json.dumps({**meta, **s}, indent=1))
        print(k, meta['counts'], meta['hydrophilic_share'])


if __name__ == '__main__':
    main()
