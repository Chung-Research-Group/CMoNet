"""Data of Figures 2b and 3b.

prefilter_curves_both.csv: share of test MOFs discarded against the share of the sought MOFs kept, per model, for
  gas separation (keep = hydrophobic: units scored above the threshold are discarded) and water harvesting
  (keep = hydrophilic: units scored below the threshold are discarded). Test predictions of each run
  (FigureS2/s9_predictions.csv) are averaged to evaluation units (group, label). For each target share r of the
  sought units kept, the threshold is set from their predictions and the share of all units on the other side is
  recorded. Seeds are averaged within a split; mean and SD are over the five splits.
charge_routes_split_auc.csv: split averages of the test ROC-AUC (Figure2/nested_per_run.csv) of the four models
  that differ in the charges in the graph and in the grid.
Usage: python3 -I prefilter_curves.py FIGURE_DATA_DIR OUTDIR
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

fd, out = Path(sys.argv[1]), Path(sys.argv[2])
P = pd.read_csv(fd / "FigureS2" / "s9_predictions.csv")
U = P.groupby(["model", "split", "seed", "group_id", "y_true"], as_index=False).score.mean()
R = np.round(np.linspace(0.80, 1.00, 201), 4)
rows = []
for m in ["CMoNet (GCCA)", "PMTransformer", "CGCNN", "MOFormer", "Descriptor RF"]:
    for (k, s_), g in U[U.model == m].groupby(["split", "seed"]):
        y, sc = g.y_true.values, g.score.values
        phob = np.sort(sc[y == 0]); phil = np.sort(sc[y == 1])[::-1]
        for r in R:
            n = int(np.ceil(r * len(phob))); t = phob[n - 1]
            rows.append(("hydrophobic", m, k, s_, r, float((sc > t).mean())))
            n = int(np.ceil(r * len(phil))); t = phil[n - 1]
            rows.append(("hydrophilic", m, k, s_, r, float((sc < t).mean())))
C = pd.DataFrame(rows, columns=["keep", "model", "split", "seed", "recall", "discarded"])
S = C.groupby(["keep", "model", "split", "recall"]).discarded.mean().reset_index()
S.groupby(["keep", "model", "recall"]).discarded.agg(["mean", "std"]).reset_index().to_csv(out / "prefilter_curves_both.csv", index=False)
S.to_csv(out / "prefilter_per_split_both.csv", index=False)
N = pd.read_csv(fd / "Figure2" / "nested_per_run.csv")
cols = ["Graph only w/o charge", "Graph only", "w/o charge", "GCCA"]
N.groupby(["model", "fold"]).auc.mean().unstack(0)[cols].to_csv(out / "charge_routes_split_auc.csv")
print("hydrophilic share of the test units:", round(U[(U.model == "CMoNet (GCCA)") & (U.seed == U.seed.min())].y_true.mean(), 3))
