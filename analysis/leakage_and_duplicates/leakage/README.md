# leakage

**Paper:** Figure 4, Table S18, Section 3.4

Leakage between duplicate structures. The test MOFs of the ungrouped splits are divided into (a) MOFs without and (b)
MOFs with another structure of the same MOF in the training or validation set, and their ROC-AUC (area under the receiver operating
characteristic curve) under the ungrouped split is compared with the ROC-AUC of the same MOFs under the grouped split.

Files:
- `fig4_delta_ci.csv`: pooled ROC-AUC of (a) and (b) under both splits, the changes Δ(a), Δ(b), Δ(b) − Δ(a), and their
  95% intervals from a bootstrap that resamples the duplicate groups (2,000 resamples)
- `fig4_per_split.csv`: the same per split (split averages)
- `each_mof_once.csv`: the change in ROC-AUC when each MOF is counted once
- `lookup_pairs.csv`, `lookup_vs_models.csv`: scoring the MOFs of (b) by the fraction of hydrophilic structures of the
  same MOF in the training and validation sets alone (ROC-AUC 0.932), compared with the models

Code: `lookup_pairs.py`, `leakage.py`.
