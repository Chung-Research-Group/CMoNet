# analysis

Outputs of the analyses behind the numbers in the manuscript and Supporting Information.
Each folder has a README that names the manuscript item it supports, says what was computed, and lists the files.
The tables and figures of the paper are rebuilt from these outputs with `paper/build_all.sh`.

All analyses use the test predictions in `results/runs/` (collected in `predictions/`). Unless stated otherwise,
a MOF (evaluation unit) is a (duplicate group, class) pair of test structures, metrics are averaged over 3 seeds
per split, and values are reported as mean (SD) over the 5 grouped splits.
