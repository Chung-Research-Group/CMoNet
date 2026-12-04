# FigureS9

- script: `figure_data/scripts/fig_roc_threshold.py` (rev2 script, unchanged; style `figstyle.py`), function `main`; run by `stageB_final/scripts/run_figs_B.py`
- status: ok
- result / error: `[{'model': 'CMoNet (GCCA)', 'n_mof': 1659, 'pooled_auc': 0.897, 'op_fpr': 0.092, 'op_tpr': 0.669, 'err_<0.25': 0.507, 'n_<0.25': 144, 'err_0.25-0.5': 0.43, 'n_0.25-0.5': 128, 'err_0.5-1': 0.198, 'n_0.5-1': 308, 'err_1-2': 0.102, 'n_1-2': 645, 'err_>2': 0.081, 'n_>2': 434}, {'model': 'PMTransformer', 'n_mof': 1658, 'pooled_auc': 0.852, 'op_fpr': 0.113, 'op_tpr': 0.62, 'err_<0.25': 0.458, 'n_<0.25': 144, 'err_0.25-0.5': 0.43, 'n_0.25-0.5': 128, 'err_0.5-1': 0.266, 'n_0.5-1': 308, 'err_1-2': 0.149, 'n_1-2': 644, 'err_>2': 0.097, 'n_>2': 434}, {'model': 'CGCNN', 'n_mof': 1659, 'pooled_auc': 0.834, 'op_fpr': 0.059, 'op_tpr': 0.341, 'err_<0.25': 0.535, 'n_<0.25': 144, 'err_0.25-0.5': 0.43, 'n_0.25-0.5': 128, 'err_0.5-1': 0.289, 'n_0.5-1': 308, 'err_1-2': 0.205, 'n_1-2': 645, 'err_>2': 0.205, 'n_>2': 434}, {'model': 'MOFormer', 'n_mof': 1437, 'pooled_auc': 0.77, 'op_fpr': 0.212, 'op_tpr': 0.613, 'err_<0.25': 0.464, 'n_<0.25': 125, 'err_0.25-0.5': 0.45, 'n_0.25-0.5': 111, 'err_0.5-1': 0.35, 'n_0.5-1': 260, 'err_1-2': 0.24, 'n_1-2': 566, 'err_>2': 0.147, 'n_>2': 375}]`
- inputs (copied here): s9_predictions.csv
- missing inputs: none
