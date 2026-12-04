# usage: julia run_cn.jl ids.txt out.tsv  -- CrystalNets on each CIF, MOF mode, SingleNodes and AllNodes run separately.
using CrystalNets
CrystalNets.toggle_warning(false); CrystalNets.toggle_export(false)
const C = "not_released/cv5_work/MEFNet_classifier/2_MEFNet_training/data/cifs"
const CLS = (Clustering.SingleNodes,)
opts(cl) = CrystalNets.Options(structure=StructureType.MOF, clusterings=[cl])
clean(s) = replace(string(s), '\t' => ' ', '\n' => " | ")
function one(id, cl)
    t0 = time()
    try
        r = determine_topology(C * id * ".cif", opts(cl))
        dt = time() - t0
        st, nm, ge = String[], String[], String[]
        for i in 1:length(r)
            g = r[i][cl]
            push!(st, !isempty(g.error) ? "failed" : ndims(g.genome) == 0 ? "0D" : g.name isa String ? "named" : "unnamed")
            push!(nm, !isempty(g.error) ? clean(g.error) : g.name isa String ? g.name : first(split(clean(sprint(show, g)), " ("; limit=2)))
            push!(ge, ndims(g.genome) == 0 ? "" : string(g.genome))
        end
        return (dt, length(r), join(st, ";"), join(nm, ";"), join(ge, ";"), clean(r), "")
    catch e
        return (time() - t0, 0, "exception", "", "", "", clean(sprint(showerror, e))[1:min(end, 300)])
    end
end
ids = readlines(ARGS[1]); out = ARGS[2]
# warm-up (compile) on a structure outside the sample; not timed
for cl in CLS; one("2004[Co][rtl]3[ASR]2", cl); end
open(out, "w") do f
    println(f, join(["coreid", "clustering", "seconds", "n_subnets", "status", "name", "genome", "result_string", "exception"], '\t'))
    for id in ids, cl in CLS
        res = one(id, cl)
        println(f, join([id, string(cl), string(round(res[1], digits=3)), string.(res[2:end])...], '\t')); flush(f)
    end
end
