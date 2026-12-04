"""R03/R09/R54 grid core (revision/code/features copy with the R18 fix: CIF charges paired to pymatgen sites by
coordinates in load_structure_and_charges; everything else unchanged).

Copied from MEFNet_package/code/3_features/physics/{cif_utils.py, ewald_grid_generator.py}
(originals are NOT modified). The Ewald arithmetic (dtypes, chunking, real/reciprocal terms,
RASPA2 auto k-cutoff) is kept line-for-line; the only change is that the Ewald sum is
evaluated at an arbitrary list of fractional points instead of the fixed (k+0.5)/30 grid.

New parts:
  * fixed-spacing grid:  n_i = ceil(|a_i| / 0.5), frac = k / n_i
  * accessibility mask:  inaccessible <=> |p - x_i| < r_i + probe for any atom image
                         (Zeo++ default radii from pyzeo-0.2.0 networkinfo.cc)
"""
from __future__ import annotations

import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
import itertools
import json
import math
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
from pymatgen.io.cif import CifParser
from scipy.spatial import cKDTree
from scipy.special import erfc

from charge_align import aligned_charges

COULOMB_CONSTANT_EV_A_PER_E2 = 14.3996454784255
SQRT_PI = sqrt(np.pi)
HERE = legacy('revision/results_revision/R18_ewald_convergence/code')
RADII_JSON = HERE / "radii_zeopp_ccdc.json"


# --------------------------------------------------------------------- cif_utils (copy)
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


def extract_cif_charges(parser: CifParser):
    block = _first_block(parser)
    for key in ("_atom_site_charge", "_atom_site_partial_charge", "_atom_site_net_charge"):
        if key in block.data:
            raw = block.data[key]
            return np.asarray([float(x) for x in raw], dtype=np.float32)
    return None


def load_structure_and_charges(cif_path: str):
    """R18 fix: charges attached to the pymatgen sites by coordinates (charge_align), not by list order."""
    parser, structure = load_structure(cif_path)
    if extract_cif_charges(parser) is None:
        raise ValueError(f"No charges found in {cif_path}")
    try:
        charges = aligned_charges(structure, _first_block(parser).data).astype(np.float32)
    except ValueError as exc:
        raise ValueError(f"{cif_path}: {exc}") from exc
    return structure, charges


# --------------------------------------------------------------------- Ewald (copy)
@dataclass
class EwaldGridConfig:
    grid_size: int = 30
    alpha: float = 0.25
    real_nmax: int = 1
    recip_hmax: int | str = "auto"
    ewald_precision: float = 1.0e-6
    real_cutoff: float = 12.0
    normalize: bool = True
    min_distance: float = 0.75
    chunk_size: int = 512
    include_self_term: bool = False


def _reciprocal_matrix(lattice) -> np.ndarray:
    recip = getattr(lattice, "reciprocal_lattice", None)
    if recip is not None:
        return np.asarray(recip.matrix, dtype=np.float64)
    A = np.asarray(lattice.matrix, dtype=np.float64)
    return 2.0 * np.pi * np.linalg.inv(A).T


def legacy_fractional_grid_points(grid_size: int) -> np.ndarray:
    """Original point set: (k+0.5)/n, C-order (ij)."""
    coords = (np.arange(grid_size, dtype=np.float32) + 0.5) / float(grid_size)
    fx, fy, fz = np.meshgrid(coords, coords, coords, indexing="ij")
    return np.stack([fx, fy, fz], axis=-1).reshape(-1, 3)


def _direct_image_shifts(nmax: int):
    return np.asarray(list(itertools.product(range(-nmax, nmax + 1), repeat=3)), dtype=np.float32)


def raspa_kvec(lengths, alpha: float, precision: float = 1.0e-6, rcut: float = 12.0):
    tol = np.sqrt(abs(np.log(precision * rcut)))
    tol1 = np.sqrt(-np.log(precision * rcut * (2.0 * tol * alpha) ** 2))
    return [max(1, int(round(0.25 + float(L) * alpha * tol1 / np.pi))) for L in lengths]


def _reciprocal_vectors(recip_hmax) -> np.ndarray:
    if np.isscalar(recip_hmax):
        hx = hy = hz = int(recip_hmax)
    else:
        hx, hy, hz = (int(v) for v in recip_hmax)
    hkls = []
    for h in range(-hx, hx + 1):
        for k in range(-hy, hy + 1):
            for l in range(-hz, hz + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                hkls.append((h, k, l))
    return np.asarray(hkls, dtype=np.int32)


def zscore_channels(grid: np.ndarray):
    out = grid.copy()
    for i in range(grid.shape[0]):
        mean = float(out[i].mean())
        std = float(out[i].std())
        if std < 1e-12:
            std = 1.0
        out[i] = (out[i] - mean) / std
    return out


def ewald_at_points(structure, charges: np.ndarray, frac_points: np.ndarray,
                    config: EwaldGridConfig):
    """phi, Ex, Ey, Ez (float64, shape (4, N)) at the given fractional points.

    Body identical to generate_grid_from_structure() of the original code.
    """
    frac_atoms = np.asarray(structure.frac_coords, dtype=np.float32)
    lattice = np.asarray(structure.lattice.matrix, dtype=np.float32)
    recip_lattice = _reciprocal_matrix(structure.lattice)
    volume = float(structure.volume)
    frac_points = np.asarray(frac_points, dtype=np.float32)

    n_points = frac_points.shape[0]
    out = np.zeros((4, n_points), dtype=np.float64)

    shifts = _direct_image_shifts(config.real_nmax)
    if isinstance(config.recip_hmax, str) and config.recip_hmax.lower() == "auto":
        edge = np.linalg.norm(lattice, axis=1)
        hmax_used = raspa_kvec(edge, config.alpha, config.ewald_precision, config.real_cutoff)
    else:
        hmax_used = int(config.recip_hmax)
    hkls = _reciprocal_vectors(hmax_used)
    kvecs = hkls @ recip_lattice
    k2 = np.sum(kvecs ** 2, axis=1)
    recip_pref = 4.0 * np.pi / volume * np.exp(-k2 / (4.0 * config.alpha ** 2)) / k2

    atom_cart_all = frac_atoms @ lattice
    kr_atom = atom_cart_all @ kvecs.T
    struct_factor = (charges[:, None] * np.exp(-1j * kr_atom)).sum(axis=0)

    for start in range(0, n_points, config.chunk_size):
        stop = min(start + config.chunk_size, n_points)
        fp = frac_points[start:stop]

        phi_real = np.zeros(fp.shape[0], dtype=np.float64)
        E_real = np.zeros((fp.shape[0], 3), dtype=np.float64)

        for shift in shifts:
            diff_frac = fp[:, None, :] - (frac_atoms[None, :, :] + shift[None, None, :])
            r_vec = diff_frac @ lattice
            r = np.linalg.norm(r_vec, axis=2)
            r_safe = np.maximum(r, config.min_distance)

            erfc_ar = erfc(config.alpha * r_safe)
            exp_ar = np.exp(-(config.alpha ** 2) * (r_safe ** 2))
            phi_term = erfc_ar / r_safe
            field_coeff = erfc_ar / (r_safe ** 3) + (2.0 * config.alpha / SQRT_PI) * exp_ar / (r_safe ** 2)

            q = charges[None, :]
            phi_real += np.sum(q * phi_term, axis=1)
            E_real += np.sum(q[:, :, None] * field_coeff[:, :, None] * r_vec, axis=1)

        r_cart = fp @ lattice
        kr_pt = r_cart @ kvecs.T
        z = struct_factor[None, :] * np.exp(1j * kr_pt)
        phi_recip = (recip_pref[None, :] * z.real).sum(axis=1)
        E_recip = np.einsum('bh,hd->bd', recip_pref[None, :] * z.imag, kvecs)

        phi_total = COULOMB_CONSTANT_EV_A_PER_E2 * (phi_real + phi_recip)
        E_total = COULOMB_CONSTANT_EV_A_PER_E2 * (E_real + E_recip)

        out[0, start:stop] = phi_total
        out[1:, start:stop] = E_total.T

    info = {"recip_hmax_used": [int(v) for v in np.atleast_1d(hmax_used)],
            "n_kvectors": int(len(hkls))}
    return out, info


# --------------------------------------------------------------------- new: grid + mask
def grid_shape(structure, target_spacing: float = 0.5, factor: int = 1):
    lengths = np.asarray(structure.lattice.abc, dtype=np.float64)
    n = np.array([math.ceil(L / target_spacing) for L in lengths], dtype=np.int64) * factor
    return n, lengths / n


def fixed_fractional_points(n) -> np.ndarray:
    """frac = k/n_i (k=0..n_i-1) along each lattice vector, C-order (i,j,k)."""
    axes = [np.arange(int(m), dtype=np.float64) / float(m) for m in n]
    f1, f2, f3 = np.meshgrid(*axes, indexing="ij")
    return np.stack([f1, f2, f3], axis=-1).reshape(-1, 3)


def load_radii():
    d = json.loads(RADII_JSON.read_text())
    return d["radii"], d["source"]


def _atom_images(structure, cutoff: float):
    """Cartesian positions of all atom images that can lie within `cutoff` of any point
    of the home cell [0,1)^3. Returns (cart (M,3), atom_index (M,))."""
    A = np.asarray(structure.lattice.matrix, dtype=np.float64)
    vol = abs(np.linalg.det(A))
    # interplanar spacing d_i = V / |a_j x a_k|
    d = np.array([vol / np.linalg.norm(np.cross(A[(i + 1) % 3], A[(i + 2) % 3])) for i in range(3)])
    m = np.ceil(cutoff / d).astype(int) + 1
    f = np.asarray(structure.frac_coords, dtype=np.float64) % 1.0
    shifts = np.array(list(itertools.product(*[range(-k, k + 1) for k in m])), dtype=np.float64)
    fr = (f[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    idx = np.tile(np.arange(len(f)), len(shifts))
    return fr @ A, idx


def accessibility_mask(structure, frac_points: np.ndarray, radii: dict, probe: float = 1.4):
    """Returns (accessible bool (N,), min distance to any atom centre (N,))."""
    symbols = [site.specie.symbol for site in structure]
    r_atom = np.array([radii[s] for s in symbols], dtype=np.float64)
    cutoff = float(r_atom.max()) + probe
    cart_img, idx = _atom_images(structure, cutoff)
    pts = np.asarray(frac_points, dtype=np.float64) @ np.asarray(structure.lattice.matrix, dtype=np.float64)
    accessible = np.ones(len(pts), dtype=bool)
    for r in np.unique(r_atom):
        sel = r_atom[idx] == r
        tree = cKDTree(cart_img[sel])
        dist, _ = tree.query(pts, k=1, distance_upper_bound=r + probe)
        accessible &= ~(dist < r + probe)      # strict: |p - x| < r + probe -> blocked
    # nearest atom distance (for the 0.75 A sanity check); only up to cutoff is exact
    dmin, _ = cKDTree(cart_img).query(pts, k=1, distance_upper_bound=cutoff + 1.0)
    return accessible, dmin
