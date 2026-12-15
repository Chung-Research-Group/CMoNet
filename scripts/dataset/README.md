# Building the data set from CoRE MOF 2024

These scripts rebuild the data of the paper from the CoRE MOF 2024 database: structure checks, water labels and K<sub>H</sub>,
duplicate groups, grouped splits, and the model inputs. `build_dataset.sh` runs all steps; each step can also be run on
its own (`--help`).

| Step | Script | Output |
|---|---|---|
| 0 | `step0_collect_cifs.py` | CIF files of the ASR structures, named `<coreid>.cif` |
| 1 | `step1_mofclassifier.py` | MOFClassifier score (CLscore) of every CIF |
| 2 | `step2_filter.py` | structures that pass the checks, have a water label and no open metal site; `labels.csv`, `target.csv` |
| 3 | `step3_topology.sh`, `step3_topology.jl` | CrystalNets topology (SingleNodes) |
| 4 | `step4_formula.py` | reduced formula |
| 5 | `step5_groups.py` | duplicate groups (metal, linker or formula, topology) |
| 6 | `step6_splits.py` | grouped 5-fold splits (70:10:20) |
| 7 | `scripts/generate_graphs.py`, `scripts/generate_grids.py` | crystal graphs and electrostatic grids |

## Inputs

| File | Content | Source |
|---|---|---|
| `ASR_data.csv` | CoRE MOF 2024 table of the all-solvent-removed (ASR) structures: `coreid`, `refcode`, `Metal Types`, `Has OMS`, `mofid-v1`, `mofid-v2`, `KH_Classes`, ... (8,856 rows; the public release holds the Supporting-Information subset) | CoRE MOF 2024 |
| `ASR_water.csv` | water Henry's constants (`coreid`, `K_H(mmol/g) Pa)`); a copy is in `data/raw/` | CoRE MOF 2024 |
| `checkers/<MOSAEC, MOFChecker, Chen-Manz, MOFClassifier>/CoREMOF_v8.csv` | per-structure results of the structure checkers | CoRE MOF 2024 team (not included here) |
| `CoREMOF2024DB/` | the unpacked database; CIF files with PACMAN charges | CoRE MOF 2024 |

The public CoRE MOF 2024 release on Zenodo (https://zenodo.org/records/15055758) holds only the structures taken from
Supporting Information (`ASR_data_SI_*.csv`, `CoREMOF2024DB_SI_*.zip`). Structures derived from the Cambridge Structural
Database (CSD) cannot be redistributed; they are rebuilt from the CSD with the CoRE MOF tools
(https://github.com/mtap-research/CoREMOF_tools), which needs a CSD licence. Of the 2,674 structures of the paper,
2,302 come from the CSD and 372 from Supporting Information.

Software: the CMoNet environment (`environment/`); MOFClassifier 0.1.2 in its own environment (it pins other versions
of PyTorch, pymatgen and scikit-learn); Julia 1.11 with CrystalNets 1.2.0 (`environment/crystalnets_julia_versions.txt`).

## Rules

- **Structure checks** (step 2): a structure is kept if MOFClassifier gives CLscore ≥ 0.5 and MOSAEC, MOFChecker and
  Chen-Manz report no error (list of criteria in the docstring of `step2_filter.py`). A structure that a checker did not
  evaluate is removed.
- **Labels**: the water classes of CoRE MOF 2024 (`KH_Classes`, from Gibbs ensemble Monte Carlo). Hydrophilic = strong,
  strong_high_loading, superstrong, superstrong_high_loading; hydrophobic = weak, weak_KH, superweak; none, unknown,
  KH_1 and eq_none are removed. For all 2,674 structures the label equals log<sub>10</sub> K<sub>H</sub> > −3.
- **Open metal sites**: structures with `Has OMS = Yes` are removed (2,458 of 5,132 labelled structures).
- **Duplicate groups** and **splits**: docstrings of `step5_groups.py` and `step6_splits.py`.

## Comparison with the stored data

Checked against the stored data (`data/`), with the database files of the CoRE MOF 2024 team:

| Output | Compared with | Result |
|---|---|---|
| step 1 on 20 example CIFs (MOFClassifier 0.1.2, `core` model) | `data/filtered/dataset/mofclassifier_scores.csv` | equal to 1e-8 |
| step 2 with the stored step 1 scores | `data/filtered/dataset/*.csv`, `data/labels.csv`, `data/target.csv` | identical (2,674 structures) |
| step 4 on the 20 example CIFs | reduced formulas in `data/groups/groups.csv` | identical |
| step 5 with the stored topologies and formulas | `data/groups/groups.csv` | identical groups |

Not run here: step 3 (CrystalNets; its result is the `topology_sn` column of `data/groups/groups.csv`), and steps 0 and 1
on the full database.

The folds of the paper (`data/splits/split_group/cv5_folds/`) were made with the procedure of step 6 before the data
set reached its final 2,674 structures, and then extended: the structures already present kept their fold, and each
added structure joined the fold of its duplicate group, or a fold chosen to keep the class balance when its group was
new. Step 6 on the final data set gives folds with the same rules but a different assignment; to compare with the
paper, use the stored folds.
