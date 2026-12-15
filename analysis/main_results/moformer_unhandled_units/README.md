# moformer_unhandled_units

**Paper:** Section 3.2 (test MOFs that MOFormer could not process)

For the test MOFs that MOFormer cannot process (no MOFid could be generated), whether the same MOFid (complete string, or
linker SMILES only) occurs in the training or validation set, where a second version of the MOFid (MOFid-v2) exists.

Files:
- `moformer_unhandled_units.csv`: one row per such MOF and split
- `moformer_unhandled_summary.csv`: counts per split

Code: `moformer_unhandled.py`.
