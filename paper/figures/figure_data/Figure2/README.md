# Figure2

- script: `figure_data/scripts/make_main.py` (rev2 script, unchanged; style `figstyle.py`), function `figure2`; run by `stageB_final/scripts/run_figs_B.py`
- status: ok
- result / error: `{'CMoNet (Mean)': (np.float64(0.014), np.float64(0.356)), 'CMoNet (Gate)': (np.float64(0.013), np.float64(0.216)), 'PMTransformer': (np.float64(0.043), np.float64(0.003)), 'CGCNN': (np.float64(0.045), np.float64(0.088)), 'MOFormer': (np.float64(0.135), np.float64(0.008)), 'recall_phobic': [np.float64(0.908), np.float64(0.848), np.float64(0.906), np.float64(0.887), np.float64(0.941), np.float64(0.788)], 'recall_philic': [np.float64(0.669), np.float64(0.711), np.float64(0.624), np.float64(0.62), np.float64(0.341), np.float64(0.613)]}`
- inputs (copied here): nested_per_run.csv, common_set_auc.csv, confusion_counts.csv
- missing inputs: none
