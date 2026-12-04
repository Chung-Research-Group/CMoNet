# CrystalNets test for topology_unknown structures (2026-11-11, test only, no training)
- Julia 1.11.9 (official tarball, julia-1.11.9/), CrystalNets 1.2.0; depot depot/, project proj/; `. env.sh` then `$JL`. See versions.txt.
- test/make_sample.py: 50 full_key (MOFid topology: v1, v2 fallback) + 50 topology_unknown, pandas sample random_state=0 -> sample.csv
- test/run_cn.jl: determine_topology(cif, Options(structure=MOF, clusterings=[SingleNodes]) and [AllNodes] separately; out_0*.tsv
  (4 processes x 25 structures; first-call compile excluded by warm-up on 2004[Co][rtl]3[ASR]2, which is not in the sample)
- test/analyze.py -> results.csv; match_any = CrystalNets RCSR names (over subnets) overlap MOFid topology set.
- test/fullset_from_coredb.py: estimate on all 2611 from the CoRE CSV topology(SingleNodes/AllNodes) columns.
