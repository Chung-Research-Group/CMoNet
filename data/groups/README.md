# Duplicate groups

Structures of the same MOF (same metal, linkers and net topology) share a `group_id`; every split keeps a group in one
set. Rule and code: `scripts/dataset/step5_groups.py` (Section 2.1 of the paper).

| File | Content |
|---|---|
| `groups.csv` | The 2,674 structures of the paper, in 1,626 groups |
| `withOMS/groups.csv` | The 5,132 structures including those with open metal sites (Table S23), in 3,316 groups |
| `mofid_drop_counts.json`, `withOMS/mofid_drop_counts.json` | MOFid strings that could not be used for a linker key, by reason (absent, no linker, refcode instead of a MOFid, ...) |

Columns: `coreid`, `group_id`, `key_coverage` (keys that linked the structure: `v1`, `v2` = metal and linkers from
MOFid-v1 or MOFid-v2 with the topology, `formula` = metal, reduced formula and topology, used for structures without a
MOFid), `metal_types`, `KH_Label_binary`, the three keys, `topology_sn` (CrystalNets 1.2.0 topology in the single-node
representation: RCSR (Reticular Chemistry Structure Resource) name or topological genome) and `reduced_formula` (pymatgen).
