#!/usr/bin/env python3
"""Step 5. Group duplicate structures of the same MOF (used to keep them in one split).

Each structure gets up to three keys, all of the form  metal | linker or formula | topology:
  metal     sorted entries of the 'Metal Types' column
  topology  CrystalNets SingleNodes topology (step 3): the distinct subnet topologies joined by '+' (interpenetration
            ignored); a subnet is named by its RCSR/database name, or 'genome(...)' when it has no name
  v1 key    linker from MOFid-v1; v2 key: linker from MOFid-v2. The linker is the '.'-joined, sorted set of MOFid SMILES
            components that contain no metal atom
  formula   reduced formula of the CIF (step 4)
A MOFid string is used only if it parses, ends with the structure's refcode, names no metal (incl. Si, As) that is
missing from 'Metal Types', and gives a non-empty linker.
Linking (union-find): structures with equal v1 keys or equal v2 keys share a group. A structure without a usable MOFid
is linked to every structure with the same formula key; structures with MOFid are not linked by formula among
themselves.

  python scripts/dataset/step5_groups.py --table work/filtered/ASR_data_without_error_unlabeled_OMS.csv \
      --topology 'work/topology/out_*.tsv' --formula work/formula.csv --out work/groups.csv

Output columns: coreid, group_id, key_coverage, metal_types, KH_Label_binary, key_v1, key_v2, key_formula, topology_sn,
reduced_formula. group_id numbers follow the row order of --table.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

METALS = set('Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La '
             'Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po Th Pa U Np Pu Am Ge Sb'
             .split())
XMETALS = METALS | {'Si', 'As'}     # for the metal cross-check only


def parse(s, v):
    """'smiles MOFid-vX.topo.catN;name' -> (SMILES components, name) or None"""
    if not isinstance(s, str) or f' MOFid-{v}.' not in s:
        return None
    smi, rest = s.split(f' MOFid-{v}.', 1)
    m = re.match(r'([^.;]*)\.([^;]*);(.*)$', rest)
    return (smi.split('.'), m.group(3)) if m else None


def elements(comp, v):
    """Element symbols of one MOFid component (v1: SMILES, v2: SELFIES)."""
    if v == 'v1':
        return {x or y for x, y in re.findall(r'\[([A-Z][a-z]?)|(Cl|Br|[BCNOSPFI])', comp)}
    out = set()     # MOFid-v2 (SELFIES): all element symbols of each token, skipping Branch/Ring control tokens
    for t in re.findall(r'\[([^\]]+)\]', comp):
        if not re.match(r'[=#]?(Branch|Ring)', t):
            out |= set(re.findall(r'[A-Z][a-z]?', t.split('_')[0]))
    return out


def linker(parts, v):
    """Sorted organic components of a MOFid (metal-containing components removed)."""
    return '.'.join(sorted(c for c in parts if c and c != '*' and not (elements(c, v) & METALS)))


def topology(r):
    """Topology of one CrystalNets result: RCSR names or topological genomes, joined for several nets."""
    t = [n if s == 'named' else f'genome({g})'
         for s, n, g in zip(r.status.split(';'), r['name'].split(';'), r.genome.split(';'))]
    return '+'.join(sorted(set(t)))


def main():
    """Group the structures by their keys (union-find) and write the groups."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--table', required=True, help='filtered table (coreid, refcode, Metal Types, mofid-v1, mofid-v2)')
    p.add_argument('--topology', required=True, help='glob of the step 3 outputs (out_*.tsv)')
    p.add_argument('--formula', required=True, help='step 4 output (coreid, reduced_formula)')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    d = pd.read_csv(a.table).set_index('coreid')
    files = sorted(glob.glob(a.topology))
    if not files:
        sys.exit(f'no topology files match {a.topology}')
    sn = pd.concat([pd.read_csv(f, sep='\t', dtype=str, keep_default_na=False) for f in files])
    sn = sn.drop_duplicates('coreid').set_index('coreid')
    miss = d.index.difference(sn.index)
    if len(miss):
        sys.exit(f'{len(miss)} structures without topology, e.g. {list(miss[:3])}')
    sn = sn.loc[d.index]
    bad = sn[(sn.exception != '') | ~sn.status.map(lambda s: set(s.split(';')) <= {'named', 'unnamed'})]
    if len(bad):
        sys.exit(f'{len(bad)} structures without a usable topology (status/exception), e.g. {list(bad.index[:3])}')
    sn['topo'] = sn.apply(topology, axis=1)
    fo = pd.read_csv(a.formula).set_index('coreid')
    if fo.reindex(d.index).reduced_formula.isna().any():
        sys.exit('structures without a reduced formula in --formula')

    rec, drop = [], {f'{v}_{k}': 0 for v in ('v1', 'v2') for k in ('absent', 'unparsed', 'refcode', 'metal', 'empty_linker')}
    for c, r in d.iterrows():
        mt = r['Metal Types'].split(',')
        metal, t = ','.join(sorted(mt)), sn.topo[c]
        keys = {}
        for v in ('v1', 'v2'):
            s = r[f'mofid-{v}']
            if not isinstance(s, str) or f' MOFid-{v}.' not in s:
                drop[f'{v}_absent'] += 1; continue
            q = parse(s, v)
            if q is None:
                drop[f'{v}_unparsed'] += 1; continue
            if q[1] != r.refcode:
                drop[f'{v}_refcode'] += 1; continue
            if set().union(*[elements(x, v) & XMETALS for x in q[0]]) - set(mt):
                drop[f'{v}_metal'] += 1; continue
            lk = linker(q[0], v)
            if not lk:
                drop[f'{v}_empty_linker'] += 1; continue
            keys[v] = f'{metal}|{lk}|{t}'
        rec.append(dict(coreid=c, key_v1=keys.get('v1', ''), key_v2=keys.get('v2', ''),
                        key_formula=f'{metal}|{fo.reduced_formula[c]}|{t}', metal_types=metal, topology_sn=t,
                        reduced_formula=fo.reduced_formula[c], has_mofid=bool(keys),
                        KH_Label_binary=r.get('KH_Label_binary', pd.NA)))
    k = pd.DataFrame(rec).set_index('coreid')

    parent = {}

    def find(x):
        """Representative of the group of x (with path compression)."""
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    no_mofid_formula = set(k.key_formula[~k.has_mofid])
    k['formula_link'] = False
    for c, r in k.iterrows():
        find(c)
        if r.key_v1: parent[find(c)] = find('V1:' + r.key_v1)
        if r.key_v2: parent[find(c)] = find('V2:' + r.key_v2)
        if r.key_formula in no_mofid_formula:
            parent[find(c)] = find('F:' + r.key_formula)
            k.at[c, 'formula_link'] = bool(r.has_mofid)
    root = pd.Series({c: find(c) for c in k.index})
    k['group_id'] = root.map({x: i for i, x in enumerate(dict.fromkeys(root))})
    k['key_coverage'] = [('formula' if not r.has_mofid else
                          '+'.join(v for v in ('v1', 'v2') if r[f'key_{v}']) + ('+formula' if r.formula_link else ''))
                         for _, r in k.iterrows()]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    k.reset_index()[['coreid', 'group_id', 'key_coverage', 'metal_types', 'KH_Label_binary', 'key_v1', 'key_v2',
                     'key_formula', 'topology_sn', 'reduced_formula']].to_csv(out, index=False)
    (out.parent / (out.stem + '_mofid_drop_counts.json')).write_text(json.dumps(drop, indent=1))
    print(f'{len(k)} structures, {k.group_id.nunique()} groups; MOFid not used: {drop}')
    print('key coverage:', k.key_coverage.value_counts().to_dict())


if __name__ == '__main__':
    main()
