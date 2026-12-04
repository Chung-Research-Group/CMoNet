"""Read a CIF structure and its per-site partial charges.
Revision copy of MEFNet_package/code/3_features/physics/cif_utils.py with the R18 fix (charge_align)."""
from __future__ import annotations

import numpy as np
from pymatgen.io.cif import CifParser

from charge_align import aligned_charges


def load_structure(cif_path: str):
    parser = CifParser(cif_path)
    try:
        structures = parser.parse_structures(primitive=False)
    except AttributeError:
        structures = parser.get_structures(primitive=False)
    if not structures:
        raise ValueError(f"No structure parsed from {cif_path}")
    return parser, structures[0]


def _first_block(parser: CifParser):
    data = parser._cif.data
    if not data:
        raise ValueError("Empty CIF data block")
    return next(iter(data.values()))


def extract_cif_charges(parser: CifParser) -> np.ndarray | None:
    block = _first_block(parser)
    for key in ("_atom_site_charge", "_atom_site_partial_charge", "_atom_site_net_charge"):
        if key in block.data:
            raw = block.data[key]
            try:
                return np.asarray([float(x) for x in raw], dtype=np.float32)
            except Exception as exc:
                raise ValueError(f"Failed to parse CIF charges from {key}: {exc}") from exc
    return None


def load_structure_and_charges(cif_path: str):
    """Load a structure and the per-site partial charges written in the CIF (_atom_site_charge).
    R18 fix: charges are attached to the pymatgen sites by coordinates (charge_align), not by list order."""
    parser, structure = load_structure(cif_path)
    if extract_cif_charges(parser) is None:
        raise ValueError(f"No charges found in {cif_path}")
    try:
        charges = aligned_charges(structure, _first_block(parser).data).astype(np.float32)
    except ValueError as exc:
        raise ValueError(f"{cif_path}: {exc}") from exc
    return structure, charges
