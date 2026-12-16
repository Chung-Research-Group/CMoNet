# operating_point

**Paper:** Table S14, Figure S2a

Precision–recall AUC (area under the curve) with each class as the positive class, balanced accuracy at the threshold −3, and the hydrophilic
recall of CMoNet (GCCA, graph-conditioned cross-attention) and PMTransformer at the same specificity (that of either model at −3, 0.80 and 0.90).

Files:
- `summary.csv`: mean and standard deviation (SD) over the five splits
- `tests.csv`: CMoNet (GCCA) minus PMTransformer (corrected t-test, 95% interval)
- `per_run.csv`: values of every run

Code: `operating_point.py`.
