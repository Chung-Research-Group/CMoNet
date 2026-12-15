# reference_pressure

**Paper:** Section 2.1 (reference pressure of the Henry's constants and its effect on the labels)

CoRE MOF 2024 reports K<sub>H</sub> as the ratio of the simulated water loading to the pressure at a reference pressure
`p_KH` chosen per structure. For the 2,674 structures, `reference_pressure.csv` gives:

- `n`, `n_hydrophilic`, `n_hydrophobic`: structures and labels
- `max_pKH_hydrophilic_Pa`: the largest reference pressure among the hydrophilic structures (Pa)
- `n_hydrophobic_pKH_ge_1000`: hydrophobic structures with a reference pressure of 1,000 Pa or higher
- `n_simulated_<p>Pa`, `agreement_<p>Pa_pct`: structures simulated at 1, 10 and 100 Pa, and the percentage of them whose
  class from the ratio of loading to pressure at that pressure equals the label
- `n_near_threshold_both_10_100Pa`, `class_change_10_vs_100Pa_pct`: structures within 0.5 log units of the threshold
  that were simulated at both 10 and 100 Pa, and the percentage of them that change class between the two pressures

The loadings at each pressure are from the CoRE MOF 2024 water data (`data/inputs/README.md`).

Code: `reference_pressure.py`.
