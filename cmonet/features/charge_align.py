"""Attach the CIF partial charges to the pymatgen sites by atomic coordinates, not by list order.

pymatgen's CIF reader may return the sites in an order different from the CIF _atom_site loop (5 structures
of the dataset). Every pymatgen site is paired with the CIF atom at the same position: fractional coordinates, periodic
minimum image over the 27 neighbouring cells, Cartesian distance with the structure lattice. The pairing must be
1:1 with every distance <= tol (0.01 A); otherwise ValueError (stop). Paired elements must be equal (assert).
"""
from __future__ import annotations

import re

import numpy as np

TOL_A = 0.01
CHARGE_KEYS = ("_atom_site_charge", "_atom_site_partial_charge", "_atom_site_net_charge")
_SHIFTS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)


def _num(s: str) -> float:
    """Number from a CIF value, ignoring a standard uncertainty in parentheses."""
    return float(re.sub(r"\(.*\)$", "", str(s).strip()))


def _element(sym: str) -> str:
    """Element symbol at the start of a CIF type symbol or label."""
    m = re.match(r"[A-Z][a-z]?", str(sym).strip())
    if not m:
        raise ValueError(f"cannot read an element from {sym!r}")
    return m.group(0)


def cif_atoms(block: dict):
    """(elements, frac (n,3), charges or None) of the CIF _atom_site loop, in loop order. `block` maps CIF tags to
    value lists (CifParser._cif.data[...].data or one block of CifParser.as_dict())."""
    sym = block.get("_atom_site_type_symbol") or block.get("_atom_site_label")
    el = [_element(s) for s in sym]
    frac = np.array([[_num(x), _num(y), _num(z)] for x, y, z in
                     zip(block["_atom_site_fract_x"], block["_atom_site_fract_y"], block["_atom_site_fract_z"])])
    q = None
    for key in CHARGE_KEYS:
        if key in block:
            q = np.asarray([_num(v) for v in block[key]], dtype=np.float64)
            break
    return el, frac, q


def pair_sites(structure, frac_cif: np.ndarray, tol: float = TOL_A) -> np.ndarray:
    """j with structure site i <-> CIF atom j[i]; ValueError unless 1:1 within tol (A)."""
    n, m = len(structure), len(frac_cif)
    if n != m:
        raise ValueError(f"{m} CIF atoms vs {n} structure sites")
    lat = np.asarray(structure.lattice.matrix, dtype=np.float64)
    fs = np.asarray(structure.frac_coords, dtype=np.float64)
    j = np.full(n, -1)
    for a in range(0, n, 256):                      # chunks keep memory small
        d = fs[a:a + 256, None, :] - frac_cif[None, :, :]
        d -= np.round(d)
        best = np.full(d.shape[:2], np.inf)
        for sh in _SHIFTS:
            best = np.minimum(best, np.linalg.norm((d + sh) @ lat, axis=-1))
        hit = best <= tol
        nh = hit.sum(1)
        if (nh != 1).any():
            i = int(np.flatnonzero(nh != 1)[0])
            raise ValueError(f"site {a + i}: {int(nh[i])} CIF atoms within {tol} A (need exactly 1)")
        j[a:a + 256] = hit.argmax(1)
    if len(np.unique(j)) != n:
        raise ValueError("coordinate pairing is not 1:1 (a CIF atom is paired twice)")
    return j


def aligned_charges(structure, block: dict, tol: float = TOL_A) -> np.ndarray:
    """CIF charges in the structure's site order (float64). Raises if charges are missing or pairing fails."""
    el, frac, q = cif_atoms(block)
    if q is None:
        raise ValueError("no _atom_site_charge in the CIF")
    j = pair_sites(structure, frac, tol)
    el_s = [s.specie.symbol for s in structure]
    bad = [i for i in range(len(j)) if el_s[i] != el[j[i]]]
    assert not bad, f"paired elements differ at sites {bad[:5]}: {[(el_s[i], el[j[i]]) for i in bad[:5]]}"
    return q[j]
