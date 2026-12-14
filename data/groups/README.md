# Duplicate groups

Structures of the same MOF (same metal, linker or formula, and topology) share a `group_id`; splits keep a group in
one set. Rule and code: `scripts/dataset/step5_groups.py`.

| Path | Content |
|---|---|
| `groups_2676/split_assignment_new.csv` | Groups used by all splits of the paper. Computed on the 2,674 structures plus the 2 structures of the earlier data set that are not in the final one; on the 2,674 structures the groups are identical to step 5 run on them alone. `mofid_drop_counts.json`: MOFid strings not used, by reason |
| `earlier/final/` | Groups of the earlier 2,611-structure data set (input of its folds, `data/splits/earlier/group/`) |
| `earlier/crystalnets_singlenodes/out_*.tsv`, `cn_65/out_*.tsv` | CrystalNets 1.2.0 SingleNodes topology of the 2,611 and of the 65 added structures (step 3 output) |
| `earlier/formula_features.csv`, `formula_features_65.csv` | Reduced formulas (step 4 output, with cell parameters) |
| `ids_65.txt` | The 65 structures added in the final data set |
| `groups_withOMS/` | The same for the data set with open metal sites (5,132 structures; topology of the 163 added OMS structures in `cn_163/`) |

Columns of `split_assignment_new.csv`: `coreid`, `group_id`, `key_coverage` (keys that linked the structure: `v1`,
`v2` = MOFid-v1/v2 linker key, `formula` = formula key), `metal_types`, `KH_Label_binary`, the keys, `topology_sn`,
`reduced_formula`.
