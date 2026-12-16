# oms_lnysc

**Paper:** Table S23 (bottom)

Structures containing a lanthanide, Y or Sc (281 of the 2,674) removed (a) from the test sets only or (b) from all sets
with retraining (`data/splits/split_lnysc/`, runs in `results/runs/regression/lnysc_removed/`).

Files:
- `lnysc_summary.csv`: mean and standard deviation (SD) over the five splits for each model and variant
- `lnysc_tests.csv`: differences between the variants (corrected t-test, 95% interval)
- `lnysc_per_run.csv`: metrics of every run

Code: `lnysc.py`.
