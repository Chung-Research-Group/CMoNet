# environment

Software versions of the paper's runs (Linux x86_64, NVIDIA RTX 4090, driver 550, CUDA 12.4). These are package
lists, not a copy of the machines: any Linux computer with conda can rebuild the same environments.

| File | Use |
|---|---|
| `conda_cmonet.yml` | CMoNet and the analyses: `conda env create -f environment/conda_cmonet.yml` |
| `conda_pmtransformer.yml` | PMTransformer benchmark (`moftransformer` 2.2.0, PyTorch 2.2.2) |
| `*_exact_builds.yml` | The same with conda build strings (Linux x86_64 only) |
| `pip_freeze_*.txt` | pip packages of each environment; `figures` = `cmonet` + `umap-learn` for the figures |
| `versions_*.txt`, `pymatgen_versions.txt`, `crystalnets_julia_versions.txt`, `gpu.txt` | Key versions, StructureMatcher settings, CrystalNets/Julia version, GPU |

The PyTorch wheels come from the PyTorch index (`--extra-index-url` in the files). Without a GPU, or with another
CUDA version, install PyTorch 2.6.0 for your system and then `pip install -r requirements.txt` (repository folder).
Graphs and grids do not depend on the GPU, and CPU predictions match the GPU ones to within about 0.003 log units;
retrained models differ slightly from the stored runs because
GPU operations are not deterministic.
