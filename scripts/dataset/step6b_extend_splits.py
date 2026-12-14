#!/usr/bin/env python3
"""Step 6b. Extend existing grouped folds to a larger data set while keeping the folds of the structures in both.

This is how the folds of the paper (data/splits/split_group/cv5_folds, 2,674 structures) were made from the folds of
the earlier 2,611-structure data set (step 6 on that set): the 2,609 structures in both keep their place in every
fold; structures no longer in the data set are dropped; each added structure is placed with its duplicate group
(step 5 groups of the new data set):
  (a) group with kept structures: the added structures take, fold by fold, the role of a kept member of the group
      (the member whose test fold is the most common in the group);
  (b, c) group of added structures only (or a single structure): the whole group goes to the test fold with the fewest
      structures of its majority class (ties: numpy default_rng(seed).choice); in each other fold it goes to
      validation if the validation set then holds at most 1/8 of that class's non-test structures, else to training.
      Groups are placed in the coreid order of their first added member.
With --previous_811 the 8:1:1 split is extended in the same pass: (a) majority split of the kept members; (b, c) the
split with the largest deficit against 0.8 / 0.1 / 0.1 for the group's majority class (ties: the same random generator,
drawn after the test fold). The paper folds need this option, because it changes the random draws.

  python scripts/dataset/step6b_extend_splits.py --groups work/groups.csv --previous data/splits/earlier/group \
      --previous_811 data/splits/earlier/split_8_1_1/split_assignment.csv --outdir work/splits_extended

Writes split_fold{0..4}.json and assignment_added.csv (rule and folds of each added structure).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

FOLDS, SETS = range(5), ('train', 'val', 'test')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--groups', required=True, help='step 5 output of the new data set')
    p.add_argument('--previous', required=True, help='folder with the previous split_fold{0..4}.json')
    p.add_argument('--previous_811', default=None, help='previous 8:1:1 assignment (coreid, split)')
    p.add_argument('--label_col', default='KH_Label_binary')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', required=True)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    g = pd.read_csv(a.groups).set_index('coreid')
    grp, lab = g.group_id, g[a.label_col].astype(int)
    prev = []
    for k in FOLDS:
        d = json.loads((Path(a.previous) / f'split_fold{k}.json').read_text())
        prev.append({i: s for s in SETS for i in d[s]})
    kept = sorted(set(prev[0]) & set(g.index))
    added = sorted(set(g.index) - set(prev[0]))
    test_fold = {i: next(k for k in FOLDS if prev[k][i] == 'test') for i in kept}
    folds = [{i: prev[k][i] for i in kept} for k in FOLDS]
    s811 = None
    if a.previous_811:
        s811 = pd.read_csv(a.previous_811).set_index('coreid').split.loc[kept].to_dict()
    rows, done = [], set()
    for i in added:
        if i in done:
            continue
        members_all = list(g.index[grp == grp[i]])
        kept_m = [j for j in members_all if j in test_fold]
        new_m = sorted(j for j in members_all if j not in test_fold)
        if kept_m:
            tf = Counter(test_fold[j] for j in kept_m)
            ref = next(j for j in kept_m if test_fold[j] == tf.most_common(1)[0][0])
            roles = {k: folds[k][ref] for k in FOLDS}
            rule, conflict = '(a) group with kept structures', len(tf) > 1
            sp = Counter(s811[j] for j in kept_m).most_common(1)[0][0] if s811 is not None else None
        else:
            y = Counter(int(lab[m]) for m in new_m).most_common(1)[0][0]
            tc = Counter(next(k for k in FOLDS if folds[k][j] == 'test') for j in folds[0] if lab[j] == y)
            low = min(tc[k] for k in FOLDS)
            tf_ = int(rng.choice([k for k in FOLDS if tc[k] == low]))
            sp = None
            if s811 is not None:
                c811 = Counter(s811[j] for j in s811 if lab[j] == y); n = sum(c811.values()) + len(new_m)
                dfc = {t: f - c811[t] / n for t, f in (('train', .8), ('val', .1), ('test', .1))}
                sp = str(rng.choice([t for t in SETS if np.isclose(dfc[t], max(dfc.values()))]))
            roles = {}
            for k in FOLDS:
                if k == tf_:
                    roles[k] = 'test'; continue
                nt = [j for j in folds[k] if lab[j] == y and folds[k][j] != 'test']
                nv = sum(folds[k][j] == 'val' for j in nt)
                roles[k] = 'val' if nv + len(new_m) <= (len(nt) + len(new_m)) / 8 else 'train'
            rule = '(b) group of added structures, class-balanced' if len(new_m) > 1 else '(c) single structure, class-balanced'
            conflict = False
        for m in new_m:
            for k in FOLDS:
                folds[k][m] = roles[k]
            if s811 is not None:
                s811[m] = sp
            rows.append(dict(coreid=m, label=int(lab[m]), group_id=int(grp[m]), rule=rule, conflict_testfold=conflict,
                             split_8_1_1=sp,
                             test_fold=next(k for k in FOLDS if roles[k] == 'test'),
                             **{f'fold{k}': roles[k] for k in FOLDS}))
            done.add(m)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'assignment_added.csv', index=False)
    ids = sorted(g.index)
    for k in FOLDS:
        s = {n: sorted(i for i in ids if folds[k][i] == n) for n in SETS}
        sets = {n: set(grp[v]) for n, v in s.items()}
        leak = len(sets['train'] & sets['test']) + len(sets['val'] & sets['test']) + len(sets['train'] & sets['val'])
        meta = dict(fold=k, n_folds=5, previous=str(Path(a.previous) / f'split_fold{k}.json'), group_file=str(a.groups),
                    n_kept=len(kept), n_added=len(added), n_dropped=len(set(prev[0]) - set(g.index)),
                    counts={n: len(v) for n, v in s.items()}, groups_shared_between_sets=leak)
        (out / f'split_fold{k}.json').write_text(json.dumps({**meta, **s}, indent=1))
        print(k, meta['counts'], 'groups shared between sets:', leak)
    if s811 is not None:
        s = {n: sorted(i for i in ids if s811[i] == n) for n in SETS}
        (out / 'split_8_1_1.json').write_text(json.dumps(dict(ratio='8:1:1', counts={n: len(v) for n, v in s.items()}, **s), indent=1))
        pd.DataFrame(dict(coreid=ids, group_id=[int(grp[i]) for i in ids], split=[s811[i] for i in ids],
                          label=[int(lab[i]) for i in ids])).to_csv(out / 'split_8_1_1_assignment.csv', index=False)
    print(f'kept {len(kept)}, added {len(added)}, dropped {len(set(prev[0]) - set(g.index))};',
          pd.DataFrame(rows).rule.value_counts().to_dict() if rows else {})


if __name__ == '__main__':
    main()
