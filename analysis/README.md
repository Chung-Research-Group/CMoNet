# analysis

Outputs of the analyses behind the numbers of the paper (main text and Supporting Information). Each folder has a README
that names the table, figure or statement it supports, says what was computed, and describes its files. The figures and
tables of the paper are rebuilt from these outputs with `bash paper/build.sh` (`paper/README.md`).

The code of each analysis is in its folder (named in its README); `common.py` holds the shared paths, loaders, metrics
and tests. `bash analysis/run_all.sh` reruns all analyses from the stored runs (CPU; about 20 minutes);
`--with-release` adds the steps that need the large files of the GitHub release.

Conventions used throughout:
- **MOF** (evaluation unit, called `material` or `unit` in the files): a (duplicate group, label) pair of test
  structures. The predicted log<sub>10</sub> K<sub>H</sub> is averaged over its structures; the MOF is classified as
  hydrophilic when this mean is −3 or higher, and the mean is the score for ROC-AUC.
- Metrics are computed per run, averaged over the three seeds (22, 32, 42) of a split ("split average"), and reported as
  mean (SD) over the five grouped splits.
- Column abbreviations: `auc` ROC-AUC, `acc` accuracy, `f1w` weighted F1-score, `mcc` Matthews correlation coefficient,
  `rec1` / `rec0` recall of the hydrophilic / hydrophobic class, `fold` = split − 1.
- Pairwise tests: `nb_*` = corrected resampled t-test over the five split averages (Nadeau and Bengio), `boot_*` /
  `ci*` = bootstrap 95% interval (hierarchical over splits and MOFs unless the README says otherwise).
- Test predictions of every run are in `predictions/` and in `results/runs/`.
