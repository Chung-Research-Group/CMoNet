# Filtered data set (step 2 of `scripts/dataset/`)

Output of `scripts/dataset/step2_filter.py` on the CoRE MOF 2024 all-solvent-removed (ASR) structures (Table S1): structure checks, water
labels, removal of the structures with open metal sites.

| Path | Content |
|---|---|
| `dataset/ASR_data_without_error.csv` | the 6,594 structures that pass all four structure checks (CoRE MOF 2024 table columns) |
| `dataset/ASR_data_without_error_unlabeled.csv` | of these, the 5,132 with a water label (`KH_Label_binary`: 1 = hydrophilic; `KH_Label_quaternary`: the four K<sub>H</sub> classes of the database) |
| `dataset/ASR_data_without_error_unlabeled_OMS.csv` | of these, the 2,674 without open metal sites (the data set of the paper) |
| `dataset/id_prop_noOMS_binary.csv`, `dataset/id_prop_withOMS_binary.csv` | `coreid,KH_Label` of the 2,674 and of the 5,132 structures |
| `dataset/filter_log.txt`, `dataset/filter_summary.csv` | number of structures removed by each check and stage |
| `dataset/mofclassifier_scores.csv` | MOFClassifier 0.1.2 score (`CLscore`) of every ASR CIF file (output of step 1, input of step 2) |
| `mofid.csv` | `mofid-v1`, `mofid-v2` of the 2,674 structures (MOFormer uses `mofid-v1`) |
