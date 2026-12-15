#!/usr/bin/env python3
"""Step 1. MOFClassifier score (CLscore) of every CIF file, used by the structure check of step 2.

The paper used MOFClassifier 0.1.2 with the 'core' model (mean CLscore of the 100 bagged models); its scores are in
data/filtered/dataset/mofclassifier_scores.csv. MOFClassifier needs its own environment (it pins other
versions of PyTorch, pymatgen and scikit-learn than CMoNet):
    python -m venv mofclassifier && . mofclassifier/bin/activate && pip install MOFClassifier==0.1.2
On first import it downloads its model files from GitHub.

  python scripts/dataset/step1_mofclassifier.py --cif_dir core/ASR --out work/mofclassifier_scores.csv

Output columns: coreid (CIF name without .cif), CLscore (empty when the CIF could not be read), error.
Finished structures are kept when the command is run again with the same --out.
"""
import argparse
import contextlib
import csv
import io
import os
import sys
from pathlib import Path


def main():
    """Score every CIF file of a folder with MOFClassifier."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cif_dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='core', choices=['core', 'qsp', 'h'])
    a = p.parse_args()
    from MOFClassifier import CLscore      # imported here so that --help works without MOFClassifier

    cifs = sorted(Path(a.cif_dir).glob('*.cif'))
    if not cifs:
        sys.exit(f'no CIF files in {a.cif_dir}')
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r['coreid'] for r in csv.DictReader(open(out, encoding='utf-8'))}
    new = not out.exists()
    with open(out, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['coreid', 'CLscore', 'error'])
        todo = [c for c in cifs if c.stem not in done]
        for i, c in enumerate(todo, 1):
            try:
                with contextlib.redirect_stderr(io.StringIO()):     # silence the per-model progress bar
                    r = CLscore.predict(root_cif=str(c), model=a.model)
                w.writerow([c.stem, repr(float(r[2])), ''])
            except Exception as e:  # noqa: BLE001
                w.writerow([c.stem, '', f'{type(e).__name__}: {e}'.replace('\n', ' ')[:300]])
            f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f'{i}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
