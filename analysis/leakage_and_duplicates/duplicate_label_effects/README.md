# duplicate_label_effects

**Paper:** Table S19 (top)

Test MOFs of the ungrouped splits that have duplicate structures in the training or validation set, grouped by the
labels of these duplicates (all the same as the MOF, mixed, all opposite): accuracy under the grouped and the ungrouped
split and the number of MOFs whose prediction changed from wrong to correct and from correct to wrong.

Files:
- `transitions.csv`: per model and duplicate type: number of MOFs, accuracy under both splits, the four transitions
- `units.csv`: one row per MOF and model: score under the ungrouped (`score_u`) and the grouped split (`score_g`), the
  labels of its duplicates, and whether each prediction is correct

Code: `duplicate_labels.py`.
