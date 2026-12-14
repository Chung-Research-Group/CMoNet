# Model inputs

The crystal graphs and electrostatic grids of all structures (`graphs/`, `grids/`) and the benchmark inputs built from
the CIF files are on the GitHub release (`bash download_data.sh --only inputs`). This folder holds the small files.

| Path | Content |
|---|---|
| `bench/cgcnn_root/` | CGCNN: `id_prop.csv` (structure id, class label), `atom_init.json`; the graph cache is on the release |
| `bench/moformer/fold{k}/` | MOFormer: MOFid-v1 strings with class labels for train/val/test of grouped split k; `id_map.csv` maps row ids to structures |
| `bench/pmt/fold{k}/` | PMTransformer: `{train,val,test}_log10kh.json` (structure id → log10 K_H) of grouped split k |
| `bench/pmt_src/fold{k}/` | PMTransformer: the same structures with class labels (`*_hydrophobicity.json`), the format its data preparation reads |
| `bench/bench_other/` | The same files for the ungrouped and deposition-year splits |
| `classification_vs_regression/` | Benchmark inputs of the classifier versions (SI Table S6) |
| `time_split_control_pmt/`, `time_split_control_pmt_src/` | PMTransformer inputs of the old-to-new control |
| `features_withOMS_add/` | Labels and K_H of the data set with open metal sites ([README](features_withOMS_add/README.md)) |

The regression wrappers in `benchmarks/wrappers/` read log10 K_H from `data/target.csv`; the class labels in these files
only define the structure lists.
