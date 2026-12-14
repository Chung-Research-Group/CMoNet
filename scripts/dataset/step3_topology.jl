# Step 3 (worker). CrystalNets topology of each CIF: MOF mode, SingleNodes clustering.
#   julia step3_topology.jl ids.txt out.tsv cif_dir
# ids.txt: one CIF name (without .cif) per line. Output columns: coreid, clustering, seconds, n_subnets, status (one per
# subnet: named, unnamed, 0D or failed), name (RCSR/database name, or the CrystalNets name of an unnamed net), genome,
# result_string, exception.
using CrystalNets
CrystalNets.toggle_warning(false); CrystalNets.toggle_export(false)
const C = rstrip(ARGS[3], '/') * "/"
const CL = Clustering.SingleNodes
clean(s) = replace(string(s), '\t' => ' ', '\n' => " | ")
function one(id)
    t0 = time()
    try
        r = determine_topology(C * id * ".cif", CrystalNets.Options(structure=StructureType.MOF, clusterings=[CL]))
        st, nm, ge = String[], String[], String[]
        for i in 1:length(r)
            g = r[i][CL]
            push!(st, !isempty(g.error) ? "failed" : ndims(g.genome) == 0 ? "0D" : g.name isa String ? "named" : "unnamed")
            push!(nm, !isempty(g.error) ? clean(g.error) : g.name isa String ? g.name : first(split(clean(sprint(show, g)), " ("; limit=2)))
            push!(ge, ndims(g.genome) == 0 ? "" : string(g.genome))
        end
        return (time() - t0, length(r), join(st, ";"), join(nm, ";"), join(ge, ";"), clean(r), "")
    catch e
        return (time() - t0, 0, "exception", "", "", "", clean(sprint(showerror, e))[1:min(end, 300)])
    end
end
ids = filter(!isempty, strip.(readlines(ARGS[1])))
isempty(ids) || one(ids[1])          # compile once before the timed runs
open(ARGS[2], "w") do f
    println(f, join(["coreid", "clustering", "seconds", "n_subnets", "status", "name", "genome", "result_string", "exception"], '\t'))
    for id in ids
        res = one(id)
        println(f, join([id, string(CL), string(round(res[1], digits=3)), string.(res[2:end])...], '\t')); flush(f)
    end
end
