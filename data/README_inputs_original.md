
## Source bundle
  - Size: 3,420,488 B, 111 files.
  - sha256: `a39b1ac1…8792`. It matches.
- The bundle is extracted unchanged in `mefnet_v3_stageB_20261125/`. All 110 per-file sha256 values in `MANIFEST.tsv` match.
- "v3" here means the dataset version: MOFClassifier scored directly. It is not the instruction 11 hyperparameter v3.

## Checks (`checks/`)
- `b1_summary.json`: paper noOMS (2,611) vs v3 (2,674).
  - Common structures: 2,609.
  - The added 65 and removed 2 match the bundle lists.
  - Common structures:
    - labels: 0 differ
    - log10 K_H: max |diff| 8.9e-16
    - mofid-v1 and mofid-v2: 0 differ
  - The 65 CIFs all carry PACMAN DDEC6 charges.
    - They have the same `_atom_site_*` columns as the package CIFs and one charge per atom.
    - The |charge sum| per cell is ≤ 9.2e-9.
    - Details are in `b1_cif65_charges.csv`.
- `b2_repro3.csv`: the stage B scripts were run on 3 existing structures and compared with the files used in training.
  - Structures: `2017[V][nan]3[ASR]9`, `2013[Co][nan]3[ASR]14`, `2012[Co][nan]3[ASR]4`.
  - Graph, grid, CGCNN cache and the PMT arrays all match exactly (max |diff| 0).
  - The PMT files are also byte-identical.
  - The MOFormer strings are identical.
- `norm_repro/`: `compute_norm_stats_B.py` reproduces `inputs_v2/norm_stats/group_fold0.json` exactly.
- `b4_*`: split comparison, the groups of the added 65, and the leakage table (`b4_split_compare.md`).

## Scripts (`code/`)
- Copies, with their diffs in `code/diffs/`. Only paths and the fixed counts were changed.
  - `make_graphs_B.py`, from `revision/code/features/make_inputs_v2_graphs.py`. The CIF dir, output dir and expected count are now arguments.
  - `compute_norm_stats_B.py`, from `revision/code/compute_norm_stats.py`. The split files are now arguments.
- Used unchanged, since all paths are already arguments:
  - `revision/code/features/generate_grids_fixed05.py`
  - `MEFNet_package/code/5_benchmarks/cgcnn/{prepare_cgcnn_data,cache_graphs}.py`
  - `.../pmt/prepare_pmt_cifs.py`, then `moftransformer.utils.prepare_data` (env `ysh_pmt3`)
  - `.../moformer/prepare_moformer_data.py` (MOFid from `mofid/mofid_v3_noOMS.csv`)
- Drivers:
  - `b3_make65.sh`: inputs of the 65
  - `b4_splits.py`: lists and splits
  - `b5_norm.sh`: normalisation statistics

## Inputs of the 65 (`features_65/`; nothing was added to the existing input folders)
| folder | contents |
|---|---|
| `graphs/` | 65/65 |
| `grids_fixed05/` | 65/65 |
| `cgcnn_root/_graph_cache/` | 65/65 |
| `pmt_prepared/total/` | 65/65 (cif, graphdata, grid, griddata16) |
| `moformer/` | 57/65 |

- The 8 MOFormer failures have `mofid-v1 = 'unknown'` in the bundle. The same rule excludes existing structures without MOFid.
- Free disk was 25 GB before and 24 GB after (`disk_log.txt`).
- `lists/v3_noOMS_2674.csv` gives the input-file presence for all 2,674.
  - Graph, grid and CGCNN are present for 2,674.
  - PMT is present for 2,673. The missing one is `2017[Al][fon]3[ASR]7`, which already failed PMT preprocessing in the paper data.
  - A MOFormer MOFid is present for 2,270.
- `grids_v3_all/` holds symlinks to the 2,674 grids, used for the statistics.

## Splits
- **v3 split (bundle):** it re-splits the data; it does not keep the old assignment.
  - Common structures in the same 8:1:1 set as the paper legacy split: 67.5%.
  - Common structures in the same cv5 test fold as the paper CrystalNets cv5: 22.9% (2,011 changed).
  - Its groups are the MOFid key groups (metal|linker|topology; unknown topology gives a singleton; 2,023 groups). They are identical to the paper legacy groups on the common structures.
  - They are not the paper CrystalNets groups (1,571): 133 CrystalNets groups are split over several v3 groups.
  - So under CrystalNets groups the v3 cv5 folds have 58–69 groups in both train and test per fold, and 17–23 in both val and test. The 8:1:1 has 42 and 13.
- **split_v2keep (`split_v2keep/`):**
  - The 2,609 common structures keep the paper assignment: legacy 8:1:1 and CrystalNets cv5 folds.
  - The 65 added:
    - 2 follow their common v3 group mates.
    - 5 follow an added mate.
    - 58 are placed class-balanced.
    - Details are in `assignment_65.csv`.
  - No leakage involves an added structure.
  - Under CrystalNets groups the cv5 folds have 0 leaking groups.
  - Two caveats:
    - The added structures have no CrystalNets group, because CrystalNets was not re-run. Their leakage under CrystalNets groups cannot be checked.
    - Of the added, 63 have no common v3 group mate, and 35 have unknown topology.
- Normalisation statistics:
  - `norm_v3/` and `norm_v2keep/`, each with `cv5_fold0-4` and `split_8_1_1`.
  - Only train structures are used, over the accessible points of `grids_v3_all`.
  - The existing statistics were not touched.
- withOMS: v3 has 5,132 structures and the paper 4,906.
  - 228 v3 structures are not in the paper set (`lists/withOMS_v3_not_in_paper.csv`). All 65 noOMS additions are among them.
  - 2 paper structures are not in v3.
  - The CIFs have not been moved.

## Instruction 18: split_v2keep_cn (the stage B split; the v3 split is not used)
- CrystalNets 1.2.0 SingleNodes was run on the 65, with the paper runner and Julia env (`code/b6_cn_65.sh`, `grouping_cn/`).
  - Result: 65/65, 0 failures.
  - The formula comes from `revision/code/r33/formula_oms.py`.
- Check on 5 existing structures (`checks/b7_check5.csv`): CrystalNets output, topology key and formula are identical to the paper outputs.
- Grouping: `code/make_groups_2676.py` (diff in `code/diffs/`).
  - It is a copy of `make_final_groups.py` with only the input loading changed. It groups paper 2,611 + 65 added = 2,676.
  - The 2 removed structures stay in the grouping only, so the paper groups are formed exactly as before.
  - `ONLY_PAPER=1` reproduces `MEFNet_package/data/splits/split_assignment_new.csv` byte-identically.
  - With the 65 added, the paper 2,611 partition and group ids are unchanged: no paper groups merge. The result has 1,628 groups.
- The 65 (`checks/b8_added65_cn_groups.csv`):
  - (a) 2 are in an existing CN group.
  - (b) 11 are in added-only groups.
  - (c) 52 are singletons.
- `split_v2keep_cn/`:
  - The 2,609 keep the paper assignment.
  - Added structures:
    - (a) follow their CN group, with 0 conflicts.
    - (b) and (c) are placed group-wise, class-balanced, with rng 42.
  - The CN leakage is 0 in every cv5 fold.
  - The 8:1:1 leakage equals the paper's: 40 train–test and 12 val–test, none with an added structure.
  - The MOFid(v3) group leakage is 0, except 1 val–test and 1 train–val group in cv5 fold 2 and 1 val–test group in fold 4. Both already exist in the paper split.
  - Compared with split_v2keep, 56 of the 65 added changed place in at least one split; 0 common structures changed.
  - The table is in `checks/b8_split_cn_table.md`.
- `norm_v2keep_cn/`: `cv5_fold0-4` and `split_8_1_1`.
