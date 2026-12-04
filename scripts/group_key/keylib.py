"""MOFid parsing and linker keys used by make_final_groups.py."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import re
from pathlib import Path
import os
import pandas as pd
V2_FIX = os.environ.get("V2_FIX", "1") == "1"
PKG = legacy('MEFNet_package')   # package root
BAD = {"unknown", "error", "na", "todo", ""}
METALS = set("Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po Th Pa U Np Pu Am Ge Sb".split())

def load():
    # row order, metal_types and KH_Label_binary come from the previous group file (its group ids are not used)
    a = pd.read_csv(PKG / "data/splits/legacy/split_assignment_old.csv").set_index("coreid")
    d = pd.read_csv(PKG / "data/dataset/ASR_data_without_error_unlabeled_OMS.csv").set_index("coreid").loc[a.index]
    return a, d

def parse(s, v):
    """'smiles MOFid-vX.topo.catN;name' -> (components list, topo list, cat, name) or None"""
    if not isinstance(s, str) or f" MOFid-{v}." not in s:
        return None
    smi, rest = s.split(f" MOFid-{v}.", 1)
    m = re.match(r"([^.;]*)\.([^;]*);(.*)$", rest)
    if not m:
        return None
    return smi.split("."), m.group(1).split(","), m.group(2), m.group(3)

def elems(comp, v):
    if v == "v1":
        toks = re.findall(r"\[([A-Z][a-z]?)|(Cl|Br|[BCNOSPFI])", comp)
        return {x or y for x, y in toks}
    if not V2_FIX:  # first element symbol of each bracket token only (misses metals in SBU tokens like [C6O13Zn4_Type-1])
        return set(re.findall(r"\[([A-Z][a-z]?)", comp))
    out = set()  # all element symbols in each token, skipping SELFIES Branch/Ring control tokens
    for t in re.findall(r"\[([^\]]+)\]", comp):
        if not re.match(r"[=#]?(Branch|Ring)", t):
            out |= set(re.findall(r"[A-Z][a-z]?", t.split("_")[0]))
    return out

def is_node(comp, v, rule):
    e = elems(comp, v)
    if e & METALS:
        return True
    if rule == "metal_only":
        return False
    return "C" not in e  # carbon-free species ([O], [OH], F ...) treated as node parts

def linker(parts, v, rule):
    return ".".join(sorted(c for c in parts if c and c != "*" and not is_node(c, v, rule)))

def topo_ok(t):
    return t != [""] and not any(x.lower() in BAD for x in t)
