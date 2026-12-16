# moformer_subset

**Paper:** Table 1 (footnote on MOFormer), Table S12 (CMoNet with graph-conditioned cross-attention, GCCA, vs MOFormer)

MOFormer cannot process structures without a MOFid. CMoNet (GCCA) and MOFormer are compared on the MOFs that MOFormer can
process, with the predictions of CMoNet averaged over the same structures.

Files:
- `set_sizes.csv`: number of structures and MOFs of this set in each split
- `runs.csv`: metrics of every run on this set
- `tests.csv`: the comparison (mean of each model, difference, splits in which CMoNet is higher, corrected t-test,
  95% interval)

Code: `moformer_subset.py`.
