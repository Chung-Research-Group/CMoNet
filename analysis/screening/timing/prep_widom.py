#!/usr/bin/env python3
"""RASPA3 Widom-insertion inputs for the 30 structures of raw/sample_30.csv (Table S21; a representative setting for
timing, not the protocol of the CoRE MOF 2024 labels).
  water   : TIP4P/2005 (Abascal & Vega 2005): O LJ eps/kB 93.2 K, sigma 3.1589 A; q(H) +0.5564, q(M) -1.1128;
            r(OH) 0.9572 A, HOH 104.52 deg, r(OM) 0.1546 A; rigid
  framework: rigid; LJ = UFF (Rappe et al. 1992; x and D from OpenBabel UFF.prm, which takes them from RDKit),
            epsilon/kB = D * 503.2195 K/(kcal/mol), sigma = x / 2^(1/6); one pseudo atom per element;
            charges = PACMAN charges of the CIF (UseChargesFrom CIF_File)
  Lorentz-Berthelot mixing, LJ cutoff 12 A, Ewald real-space cutoff 12 A (shifted, no tail corrections, as in the
  RASPA3 water examples), Ewald (RASPA3 default precision), 298 K
  unit cells: n_i = floor(24 / w_i) + 1 so that every perpendicular width of the super cell exceeds 2 x 12 A
  CIF for RASPA: the dataset CIF rewritten in P1 with _atom_site_label = element symbol (RASPA3 looks pseudo atoms up by
  label), same fractional coordinates and charges. Output: <work>/<mof_id>/{framework.cif, force_field.json,
  water.json, simulation.json}; uff_parameters.csv.
Usage: python prep_widom.py <cif_dir> <UFF.prm of OpenBabel> <work dir> <cycles>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

HERE = Path(__file__).resolve().parent
CIF, PRM, W, CYC = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
S = pd.read_csv(HERE / 'raw/sample_30.csv')
uff = {}
for l in open(PRM):
    t = l.split()
    if t and t[0] == 'param':
        typ = t[1]; el = typ.rstrip('_0123456789+').split('_')[0]
        el = typ[:2].rstrip('_0123456789+') if len(typ) > 1 and typ[1].islower() else typ[0]
        uff.setdefault(el, set()).add((float(t[4]), float(t[5])))
def read_cif(f):
    """Cell parameters and atom-site rows of a CIF."""
    L = open(f).read().splitlines(); cell = {}; hdr, rows, inl = [], [], False
    for l in L:
        s = l.strip(); t = s.split()
        if t and t[0].startswith('_cell_'):
            cell[t[0]] = float(t[1].split('(')[0])
        if s.startswith('_atom_site_'):
            if not inl: hdr = []; inl = True
            hdr.append(t[0]); continue
        if inl and t and not s.startswith(('_', 'loop_', '#')) and len(t) == len(hdr):
            rows.append(dict(zip(hdr, t)))
        elif inl and rows and (not s or s.startswith(('loop_', '_'))):
            inl = False
    return cell, rows
rows_uff, ffel = [], set()
W.mkdir(parents=True, exist_ok=True)
for _, r in S.iterrows():
    m = r.mof_id; d = W / m; d.mkdir(exist_ok=True)
    cell, at = read_cif(CIF / f'{m}.cif')
    assert len(at) == r.n_atoms, (m, len(at), r.n_atoms)
    el = [a['_atom_site_type_symbol'] for a in at]
    with open(d / 'framework.cif', 'w') as f:
        f.write('data_framework\n')
        for k in ('_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma'):
            f.write(f'{k} {cell[k]}\n')
        f.write("_symmetry_space_group_name_H-M 'P 1'\n_symmetry_Int_Tables_number 1\nloop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n")
        f.write('loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_charge\n')
        for a, e in zip(at, el):
            f.write(f"{e} {e} {a['_atom_site_fract_x']} {a['_atom_site_fract_y']} {a['_atom_site_fract_z']} {a['_atom_site_charge']}\n")
    pa, si = [], []
    for e in sorted(set(el)):
        v = uff[e]; assert len(v) == 1, (e, v)        # x and D are the same for all UFF types of an element
        x, D = next(iter(v)); eps, sig = D * 503.2195, x / 2 ** (1 / 6); ffel.add((e, x, D, eps, sig))
        pa.append(dict(name=e, framework=True, print_to_output=True, element=e, print_as=e, mass=float(Element(e).atomic_mass), charge=0.0))
        si.append(dict(name=e, type='lennard-jones', parameters=[round(eps, 5), round(sig, 5)], source='UFF (Rappe 1992), OpenBabel UFF.prm'))
    pa += [dict(name='Ow', framework=False, print_to_output=True, element='O', print_as='O', mass=15.9994, charge=0.0),
           dict(name='Hw', framework=False, print_to_output=True, element='H', print_as='H', mass=1.008, charge=0.5564),
           dict(name='Mw', framework=False, print_to_output=False, element='', print_as='', mass=0.0, charge=-1.1128)]
    si.append(dict(name='Ow', type='lennard-jones', parameters=[93.2, 3.1589], source='TIP4P/2005'))
    json.dump(dict(PseudoAtoms=pa, SelfInteractions=si, MixingRule='Lorentz-Berthelot', TruncationMethod='shifted',
                   TailCorrections=False), open(d / 'force_field.json', 'w'), indent=1)
    h = 0.9572; th = np.radians(104.52 / 2)
    json.dump(dict(CriticalTemperature=647.096, CriticalPressure=2.2064e7, AcentricFactor=0.3442920843, Type='rigid',
                   pseudoAtoms=[['Ow', [0.0, 0.0, 0.0]], ['Hw', [h * np.sin(th), 0.0, h * np.cos(th)]],
                                ['Hw', [-h * np.sin(th), 0.0, h * np.cos(th)]], ['Mw', [0.0, 0.0, 0.1546]]]),
              open(d / 'water.json', 'w'), indent=1)
    a_, b_, c_ = (cell[f'_cell_length_{x}'] for x in 'abc')
    al, be, ga = np.radians([cell['_cell_angle_alpha'], cell['_cell_angle_beta'], cell['_cell_angle_gamma']])
    M = np.array([[a_, 0, 0], [b_ * np.cos(ga), b_ * np.sin(ga), 0],
                  [c_ * np.cos(be), c_ * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga), 0]])
    M[2, 2] = np.sqrt(c_ * c_ - M[2, 0] ** 2 - M[2, 1] ** 2)
    V = abs(np.linalg.det(M))
    nuc = [int(np.floor(24.0 / (V / np.linalg.norm(np.cross(M[(i + 1) % 3], M[(i + 2) % 3]))))) + 1 for i in range(3)]
    json.dump(dict(SimulationType='MonteCarlo', NumberOfCycles=CYC, NumberOfInitializationCycles=0, PrintEvery=max(CYC // 10, 1),
                   NumberOfThreads=1,
                   Systems=[dict(Type='Framework', Name='framework', NumberOfUnitCells=nuc, ExternalTemperature=298.0,
                                 ChargeMethod='Ewald', UseChargesFrom='CIF_File', CutOff=12.0)],
                   Components=[dict(Name='water', IdealGasRosenbluthWeight=1.0, WidomProbability=1.0, CreateNumberOfMolecules=0)]),
              open(d / 'simulation.json', 'w'), indent=1)
pd.DataFrame(sorted(ffel), columns=['element', 'uff_x_A', 'uff_D_kcal_mol', 'epsilon_K', 'sigma_A']).to_csv(HERE / 'uff_parameters.csv', index=False)
print('prepared', len(S), 'in', W)
