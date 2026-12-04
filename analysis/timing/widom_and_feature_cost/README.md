# R31: cost per structure, RASPA3 Widom vs the CMoNet pipeline (instruction 7, part 2)

## Structures
- `scripts/pick_30.py` → `sample_30.csv`.
- Of the 2,611 structures, the 13 with zero accessible grid points were removed, leaving 2,598.
- These were sorted by cell volume and cut into 30 equal-count bins, with one structure drawn per bin (numpy seed 0).
- Range: 749 to 21,002 Å³ and 38 to 624 atoms.

## Widom (RASPA3 3.0.24, `~/miniconda3/envs/raspa3`)
Settings as instructed:
- Water: TIP4P/2005, rigid. O: ε/kB 93.2 K, σ 3.1589 Å. qH +0.5564, qM −1.1128. O–H 0.9572 Å, angle 104.52°, O–M 0.1546 Å.
- Framework: UFF LJ from openbabel `UFF.prm` (ε/kB = D·503.2195 K, σ = x/2^(1/6)), listed in `uff_parameters.csv`. Charges are PACMAN, read from the CIF (`UseChargesFrom: CIF_File`).
- Lorentz–Berthelot mixing; LJ cutoff 12 Å; Ewald; 298 K; rigid framework.
- Unit cells: n_i = floor(24 / w_i) + 1, where w_i is the perpendicular width, so each direction is longer than 2 × cutoff.
- CPU: 1 thread (`NumberOfThreads 1`, `OMP_NUM_THREADS=1`). Each run is pinned to its own core with taskset, with 15 runs side by side on 15 separate cores.

Choices not set by the instruction:
- LJ is shifted at the cutoff, with no tail correction.
- Ewald precision is the RASPA3 default (1e-6).
- No initialisation cycles.
- One cycle is 20 insertions (RASPA3 default).
- Relative error = RASPA3 "+/-" of the Henry coefficient divided by the coefficient. The "+/-" is the 95% half-width from 5 blocks.

Cycles to reach ≤ 10% (`scripts/run_widom.py`):
1. Run 1,000 cycles.
2. N = cycles · (error / 0.10)², rounded up to a multiple of 1,000, then run again from scratch.
3. If the error is still above 10%, repeat once more (stage 3).
4. N above 100,000 cycles is not run; only the extrapolated N and time are reported.

For structures that never reached 10%, `time_table_30.csv` gives `widom10_basis = extrapolated`. The value is extrapolated from the longest real run, using that run's time per cycle.

Example input (smallest structure): `raspa_input_example/`. All run directories are in `revision/R31_widom_work/main/` (114 MB, not in the tarball).

## CMoNet side (same 30 structures, CPU 1 thread, one core)
Measured again on these 30 structures with the instruction-6 scripts; the instruction-6 values were for 20 other structures.
- `pacman_s`: PACMAN charges (`scripts/time_pacman.py`, pacman env, CPU).
- `grid_s`: new 0.5 Å grid with mask (`scripts/time_features.py`). `grid_stored_gen_s` is the time recorded when the grids were first made (`R31_R37_inventory/grid_time_stored_all.csv`).
- `graph_s`: graph build.
- `infer_*`: CMoNet (Mean) inference with v2 run `best_none_f0_s22` (`scripts/time_infer.py`). Load (npz, normalisation, collate) and forward pass; median of 5 repeats after one warm-up.
- `cmonet_pipeline_s` = pacman + grid + graph + inference.

## Results (`scripts/summarize.py` → `time_table_30.csv`, `time_table_summary.csv`)
| item (per structure) | median | min | max |
|---|---|---|---|
| Widom, wall s per 1,000 cycles | 36.7 | 10.5 | 118.6 |
| Widom cycles to ≤10%, all 30 (7 extrapolated) | 3,500 | 1,000 | 3.1 × 10⁶ |
| Widom wall s to ≤10%, all 30 | 121 | 18 | 1.3 × 10⁵ |
| Widom wall s to ≤10%, 23 reached | 99.6 | 17.9 | 3,689 |
| PACMAN s | 0.46 | 0.13 | 3.84 |
| grid s (measured) | 0.50 | 0.055 | 85.2 |
| grid s (stored at generation) | 0.84 | 0.11 | 166.8 |
| graph s | 0.073 | 0.012 | 0.49 |
| inference s (load + forward) | 0.011 | 0.005 | 0.058 |
| CMoNet pipeline s | 1.29 | 0.32 | 88.5 |
| Widom to 10% / CMoNet pipeline | 74× | 5.5× | 2.7 × 10⁵× |

- 23 of 30 structures reached ≤10%: 14 within 1,000 cycles, 9 more within 3,000 to 92,000 cycles.
- 7 structures did not reach it:
  - Two ran out of stages: rtl (14% at 26,000 cycles) and nod (12% at 21,000 cycles).
  - Five had an extrapolated N above 100,000 cycles: pcu12, sql9, Cd-dia, Nd, In-bwt.
  - 5 of these 7 have database K_H > 5 × 10⁻⁴ (3 above 10⁻³). Near and above the hydrophilic side the average is dominated by a few strongly binding insertions, so the error converges slowly.
- The largest grid times come from the largest cells (13,000 to 21,000 Å³: 33 s and 85 s).

## Widom vs database K_H (reference only, not for the manuscript)
`widom_vs_database.csv`, `widom_vs_database.png`.
- 25 structures have a Widom value; the 5 that were extrapolated only have none.
- Pearson r = 0.905 and Spearman 0.915 on log10.
- Median log10(Widom/database) = 0.09.
- 24 of 25 fall on the same side of 10⁻³.
- The database settings are not identical to these settings (force field details, tail treatment and so on).

## Logs
`run_all.log` (order and uptime), `widom.log`, `widom_runs.csv` (every run), `widom_summary.csv`, `time_*.log`.

Note: `run_all.sh` first waited for the R37 queue runner to exit. That runner exits only when a STOP file exists, so the chain sat idle from 2026-11-18 21:59 until a STOP file was added at 2026-11-19 14:38. The measurements are not affected: during the measurements no GPU jobs or other users' jobs were running (checked with nvidia-smi and uptime).
