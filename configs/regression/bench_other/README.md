# Benchmarks on the ungrouped and deposition-year splits

PMTransformer training settings (`hparams.yaml` of each run) for the benchmark runs outside the grouped 5-fold CV:
`pmt_checkpoints/ungrouped/pmt_f{k}_s{seed}` (ungrouped fold k) and `pmt_checkpoints/time/pmt_time_s{seed}`
(deposition-year split). Metrics and test predictions of these runs are in `results/runs/regression/ungrouped_bench/`
and `results/runs/regression/time_bench/`.

- Target: log<sub>10</sub> K<sub>H</sub> regression on the 2,674 structures; a MOF is hydrophilic if its predicted log<sub>10</sub> K<sub>H</sub> is at least -3.
- Seeds 22, 32 and 42.
- CGCNN: ungrouped fold k uses the tuned parameters of grouped fold k (`params_tuned/tune_C_cgcnn_f{k}.json`);
  the deposition-year split uses those of fold 0.
- MOFormer and PMTransformer: the original settings of each model (MOFormer: learning rate 0.01, weight decay 1e-6,
  batch 64, dropout 0.1, backbone learning rate x0.005, 200 epochs, patience 10).
- Training weights and evaluation units use the CrystalNets duplicate groups (`data/groups/groups_2676`), as for CMoNet.
- PMTransformer and MOFormer skip the structures they cannot featurize (PMTransformer: `2017[Al][fon]3[ASR]7`;
  MOFormer: structures without a MOFid).

## Descriptor random forest

`benchmarks/wrappers/train_rf_reg.py` (CPU). Features (60 columns): 6 Zeo++ pore descriptors, one-hot of the 25 most common
metals plus a Ln/Y/Sc flag, 12 element and pattern counts from the MOFid-v1 linker SMILES plus a "no MOFid" flag, and a
one-hot of the 15 most common topologies (`analysis/descriptor_rf/`).
`RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features='sqrt')`, trained on train+val with a sample
weight of 1/n per (duplicate group, label) unit, seeds 22, 32 and 42.

| split | test ROC-AUC (MOF level) |
|---|---|
| grouped 5-fold CV, mean ± SD of 15 runs | 0.785 ± 0.025 |
| deposition-year split (454 MOFs) | 0.713 ± 0.001 |
