# timing

**Paper:** Table S21 (computing time per structure); the times also weight the screening estimate of Table S20.

Computing time per structure on one CPU core for 30 structures of the data set, drawn at random, one from each of 30
bins of equal size sorted by cell volume (749 to 21,002 Å³, 38 to 624 atoms).

**Widom insertion** (RASPA3 3.0.24): TIP4P/2005 water, Universal Force Field (UFF) Lennard-Jones parameters (`uff_parameters.csv`) with
Lorentz–Berthelot mixing, PACMAN charges from the CIF, rigid framework, 298 K, 12 Å cutoff with a shifted potential
and no tail correction, Ewald summation with a precision of 10⁻⁶, enough unit cells for each direction to exceed twice
the cutoff. Input files of one run: `raspa_input_example/`. The relative error is the 95% half-width reported by RASPA
divided by K<sub>H</sub>. Each structure was run for 1,000 cycles; when the error was above 10%, the number of cycles
needed was estimated from it and the run repeated (at most twice). For the 7 structures that did not reach 10% within
100,000 cycles, the time to 10% is extrapolated from the longest run (`widom_to_10pct_basis = extrapolated`).

**CMoNet**: PACMAN charges, the 0.5 Å electrostatic grid with the accessibility mask (`scripts/generate_grids.py`), the
crystal graph (`scripts/generate_graphs.py`), and inference of one CMoNet (GCCA, graph-conditioned cross-attention) model (loading the inputs and the
forward pass; median of 5 repeats after one warm-up).

Files:
- `time_per_structure.csv`: one row per structure; times in seconds
- `time_summary.csv`: median, minimum and maximum of each step (Table S21)
- `widom_runs.csv`: every Widom run (cycles, wall time, K<sub>H</sub>, relative error)
- `uff_parameters.csv`: Lennard-Jones parameters of the framework atoms
- `raspa_input_example/`: RASPA3 input of the smallest structure
- `raw/`: the 30 structures (`sample_30.csv`) and the measured time of each CMoNet step (`time_<step>.csv`)

Code: `time_steps.py` (CMoNet steps), `prep_widom.py` and `run_widom.py` (RASPA3), `summarize.py`; per-step times in `raw/`.
