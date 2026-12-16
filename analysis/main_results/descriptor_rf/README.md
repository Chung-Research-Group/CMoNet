# descriptor_rf

**Paper:** Table 1 (three descriptor random forest (RF) rows), Tables S12 and S22, Section 3.1

Random forest on 60 descriptors (6 Zeo++ pore descriptors, metal one-hot with an Ln/Y/Sc flag, element counts of the
MOFid-v1 linker SMILES strings, topology one-hot; `benchmarks/wrappers/train_rf_reg.py`), alone and with statistics of the
partial charges (PACMAN or extended charge equilibration, EQeq). Structures whose MOFid-v1 is `unknown` (404) get zero linker counts.

Files:
- `descriptor_features_2674.csv`: the 60 descriptors of each structure
- `charge_stats_pacman.csv`, `charge_stats_eqeq.csv`: charge statistics added for the "+ PACMAN" / "+ EQeq" models
- `rf_runs.csv`: metrics of each descriptor RF run (5 grouped splits and the deposition-year split, 3 seeds;
  runs in `results/runs/regression/rf` and `results/runs/regression/time_bench/rf`; the runs with charge statistics are in
  `results/runs/descriptor_rf/`)
- `per_run.csv`, `per_split.csv`: grouped-CV metrics per run and per split (mean of 3 seeds), with CMoNet (GCCA, graph-conditioned cross-attention) for reference
- `table1_rows.csv`: mean (standard deviation, SD) over the 5 splits, as in Table 1
- `nb_tests.csv`: pairwise Nadeau-Bengio corrected t tests of the split-wise ROC-AUC (area under the receiver operating
  characteristic curve)

Code: `rf_stats.py`; the runs: `benchmarks/wrappers/train_rf_reg.py [--charge_stats pacman|eqeq]`.
