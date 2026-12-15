"""Back end of the CMoNet app: partial charges, graph and grid, prediction with the 15 trained models, and the data
for the potential-field plots. Used by app/app.py; can also be used without Streamlit."""
import hashlib
import importlib.util
import io
import os
import re
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CMONET_ROOT', str(ROOT))
sys.path.insert(0, str(ROOT / 'cmonet'))
import engine as E  # noqa: E402
import torch  # noqa: E402


def _load(name, rel):
    """Import a module from a file of the repository."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GRAPHS = _load('cmonet_generate_graphs', 'cmonet/features/generate_graphs.py')
GRIDS = _load('cmonet_generate_grids', 'cmonet/features/grid_builder.py')
ARI = GRAPHS.AtomInitializer(str(ROOT / 'cmonet/features/atom_init.json'))
GDF = GRAPHS.GaussianDistance(dmin=0, dmax=8.0, step=0.2)
RUNS = sorted((ROOT / 'results/runs/regression/group').glob('best_gcca_f*_s*'))
THRESHOLD = E.THRESHOLD


def safe_id(name):
    """File-name-safe structure id from an uploaded file name."""
    stem = Path(name).stem
    return re.sub(r'[^A-Za-z0-9_.\-\[\]]+', '_', stem) or 'structure'


def clean_cif(cif_text):
    """Keep only the data block that holds the atoms. Some tools (e.g. older PACMAN output) write an empty
    'data_' block before the real one, which makes the charge reader look at the wrong block."""
    parts = re.split(r'(?m)^(?=data_)', cif_text)
    blocks = [p for p in parts if p.startswith('data_')]
    if len(blocks) <= 1:
        return cif_text
    atoms = [p for p in blocks if re.search(r'(?m)^\s*_atom_site_fract_x', p)]
    return parts[0] + atoms[0] if len(atoms) == 1 else cif_text


def has_charges(cif_text):
    """True if the CIF text has an _atom_site_charge column."""
    return re.search(r'^\s*_atom_site_charge\b', cif_text, flags=re.M) is not None


def cif_charges(cif_text):
    """Values of the _atom_site_charge column (floats; NaN where unreadable), or None if there is no such column."""
    lines = cif_text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower() != 'loop_':
            continue
        tags, j = [], i + 1
        while j < len(lines) and lines[j].strip().startswith('_'):
            tags.append(lines[j].split()[0].lower())
            j += 1
        if '_atom_site_charge' not in tags:
            continue
        col, vals = tags.index('_atom_site_charge'), []
        while j < len(lines):
            t = lines[j].strip()
            if not t or t.startswith('#'):
                j += 1
                continue
            if t.startswith(('_', 'loop_', 'data_')):
                break
            parts = t.split()
            try:
                vals.append(float(re.sub(r'\(.*\)$', '', parts[col])))
            except (IndexError, ValueError):
                vals.append(float('nan'))
            j += 1
        return np.array(vals, dtype=float)
    return None


def charges_usable(cif_text, tol=0.1):
    """True if the CIF has a full, numeric, non-zero, near-neutral (|sum| < tol e) charge column."""
    q = cif_charges(cif_text)
    return q is not None and q.size > 0 and bool(np.all(np.isfinite(q))) and float(np.abs(q).max()) > 1e-6 \
        and abs(float(q.sum())) < tol


def pacman_available():
    """True if PACMAN-charge is installed."""
    return importlib.util.find_spec('PACMANCharge') is not None


def assign_pacman(cif_path):
    """PACMAN DDEC6 charges (neutral, with atom typing). Returns the path of <name>_pacman.cif."""
    if not pacman_available():
        raise RuntimeError('this CIF has no _atom_site_charge and PACMAN is not installed (pip install PACMAN-charge)')
    with redirect_stdout(io.StringIO()):
        from PACMANCharge import pmcharge
        pmcharge.predict(cif_file=str(cif_path), charge_type='DDEC6', digits=10, atom_type=True, neutral=True,
                         keep_connect=True)
    out = Path(str(cif_path)[:-4] + '_pacman.cif')
    if not out.exists():
        raise RuntimeError('PACMAN did not write a charged CIF')
    return out


def featurize(cif_path, sid, work):
    """Graph and grid of one charged CIF in <work>/graphs and <work>/grids. Returns the grid statistics."""
    g = Path(work) / 'graphs'
    r = Path(work) / 'grids'
    g.mkdir(parents=True, exist_ok=True)
    r.mkdir(parents=True, exist_ok=True)
    np.savez(g / f'{sid}.npz', **GRAPHS.process_cif(str(cif_path), ARI, GDF, 12, 8.0, strict=True))
    _, _, stats = GRIDS.build_one(str(cif_path), str(r / f'{sid}.npz'))
    return stats


def load_models(device='cpu'):
    """The 15 trained CMoNet (GCCA) models with the grid statistics of their training sets."""
    if not RUNS:
        raise RuntimeError(f'no trained models in {ROOT / "results/runs/regression/group"}')
    return [(r.name,) + E.load_run(str(r), torch.device(device))[:3] for r in RUNS]


def predict(models, ids, work, device='cpu'):
    """{id: (mean, std, [15 predictions])} of log10 K_H."""
    groups = E.read_groups(None, ids)
    per = {i: [] for i in ids}
    for name, model, config, stats in models:
        config.graph_dir, config.grid_dir = str(Path(work) / 'graphs'), str(Path(work) / 'grids')
        config.batch_size, config.num_workers = 4, 0
        task = E.Task.from_dict(E.PAPER_TASK)
        pr = E.predict_loader(model, E.make_loader(ids, {}, groups, config, stats, False, task),
                              torch.device(device), task)
        for i, p in zip(pr.id, pr.pred):
            per[i].append(float(p))
    return {i: (float(np.mean(v)), float(np.std(v, ddof=1)), v) for i, v in per.items()}


def structure_for_plot(cif_path):
    """Cartesian coordinates (A), element symbols, partial charges, and lattice matrix of a CIF."""
    s, q = GRIDS.G.load_structure_and_charges(str(cif_path))
    return s.cart_coords, [sp.symbol for sp in s.species], np.asarray(q, float), np.asarray(s.lattice.matrix)


def potential_points(grid_file, max_points=20000, seed=0):
    """Cartesian positions (A) and potential (V) of the accessible grid points, subsampled to max_points."""
    z = np.load(grid_file)
    acc, phi, lat, n = z['accessible'], z['grid'][0], z['lattice'], z['n']
    idx = np.argwhere(acc)
    if len(idx) > max_points:
        idx = idx[np.random.default_rng(seed).choice(len(idx), max_points, replace=False)]
    frac = idx / n[None, :]          # fixed_fractional_points: point i at fraction i / n
    return frac @ lat, phi[tuple(idx.T)], int(acc.sum()), int(acc.size)


def potential_volume(grid_file, spacing=0.3, max_points=200_000):
    """Potential and accessibility resampled onto a regular Cartesian grid over the bounding box of the unit cell, for
    isosurface and volume rendering. Periodic trilinear interpolation in fractional coordinates; points outside the
    cell get phi = 0 and accessibility 0. Returns x, y, z, phi (V), acc (0-1), lattice."""
    from scipy.ndimage import map_coordinates
    z = np.load(grid_file)
    phi_g, acc_g, lat, n = z['grid'][0].astype(np.float64), z['accessible'].astype(np.float64), z['lattice'], z['n']
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ lat
    lo, hi = corners.min(0), corners.max(0)
    h = max(spacing, (np.prod(hi - lo) / max_points) ** (1 / 3))
    axes = [np.arange(lo[d], hi[d] + h / 2, h) for d in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing='ij')
    cart = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    frac = cart @ np.linalg.inv(lat)
    inside = np.all((frac >= -1e-9) & (frac < 1 + 1e-9), axis=1)
    coords = (np.mod(frac, 1.0) * n[None, :]).T
    phi = map_coordinates(phi_g, coords, order=1, mode='grid-wrap')
    acc = map_coordinates(acc_g, coords, order=1, mode='grid-wrap')
    phi[~inside] = 0.0
    acc[~inside] = 0.0
    phi = np.where(acc >= 0.5, phi, 0.0)       # framework interior: no potential shown
    return X.ravel(), Y.ravel(), Z.ravel(), phi, acc, lat


def potential_slice(grid_file, axis, index):
    """2D potential (V, relative to the pore average) of one grid plane; inaccessible points are NaN."""
    z = np.load(grid_file)
    phi = np.where(z['accessible'], z['grid'][0], np.nan)
    phi = phi - np.nanmean(phi)                    # relative to the pore average, as in the 3D view
    return np.take(phi, index, axis=axis), z['n']


def file_hash(data):
    """Short hash of the file content."""
    return hashlib.sha256(data).hexdigest()[:16]


def new_workdir():
    """New temporary folder."""
    return tempfile.mkdtemp(prefix='cmonet_app_')


def remove_workdir(path):
    """Delete a temporary folder."""
    shutil.rmtree(path, ignore_errors=True)


def check_structure(cif_text):
    """Parse a CIF and look for things that change the prediction: partial occupancy and small isolated molecules
    (guests or solvent). Returns (n_atoms, notes). Raises ValueError with a plain message if the CIF cannot be read."""
    import warnings
    from pymatgen.core import Structure
    from pymatgen.analysis.local_env import CovalentRadius
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            st = Structure.from_str(cif_text, fmt='cif')
    except Exception as e:  # noqa: BLE001
        raise ValueError('this file could not be read as a crystal structure (CIF)') from e
    notes = []
    if not st.is_ordered:
        notes.append('partial occupancy (disorder) in the CIF')
    n = len(st)
    rad = np.array([CovalentRadius.radius.get(site.species.elements[0].symbol, 1.5) for site in st])
    i, j, _, d = st.get_neighbor_list(3.5)
    bond = d < 1.25 * (rad[i] + rad[j])
    if n:
        adj = coo_matrix((np.ones(bond.sum()), (i[bond], j[bond])), shape=(n, n))
        _, comp = connected_components(adj, directed=False)
        sizes = np.bincount(comp)
        small = sizes[sizes <= max(30, int(0.05 * n))]
        if len(small) and sizes.max() > small.max():
            notes.append(f'{len(small)} small isolated molecule(s), possibly guests or solvent')
    return n, notes


_INDEX = None


def dataset_entry(name):
    """Row of the paper's dataset for a file named like a CoRE MOF 2024 id, or None."""
    global _INDEX
    if _INDEX is None:
        import csv
        with open(Path(__file__).with_name('dataset_index.csv')) as f:
            _INDEX = {r['coreid']: r for r in csv.DictReader(f)}
    stem = Path(name).stem
    for key in (stem, re.sub(r'_pacman$', '', stem)):
        if key in _INDEX:
            r = _INDEX[key]
            return dict(coreid=key, log10_KH_sim=float(r['log10_KH_sim']), test_split=int(r['test_split']))
    return None
