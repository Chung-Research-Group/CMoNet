"""CMoNet app: drop a CIF file, get the predicted water Henry's constant and see the pore electrostatic potential.

Run from the repository folder:
    streamlit run app/app.py
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

st.set_page_config(page_title='CMoNet', page_icon=str(Path(__file__).resolve().parent / 'assets' / 'favicon.png'),
                   layout='centered', initial_sidebar_state='collapsed')

BLUE, ORANGE, INK, MUTED, LINE = '#2563eb', '#d97706', '#1f2937', '#6b7280', '#e5e7eb'

ELEMENT_COLORS = {'H': '#e8e8e8', 'C': '#555555', 'N': '#3050f8', 'O': '#ff2010', 'F': '#90e050', 'P': '#ff8000',
                  'S': '#e6c619', 'Cl': '#1ff01f', 'Br': '#a62929', 'I': '#940094', 'B': '#ffb5b5',
                  'Si': '#f0c8a0', 'Zn': '#7d80b0', 'Cu': '#c88033', 'Co': '#f090a0', 'Ni': '#50d050',
                  'Fe': '#e06633', 'Mn': '#9c7ac7', 'Cr': '#8a99c7', 'V': '#a6a6ab', 'Ti': '#bfc2c7',
                  'Zr': '#94e0e0', 'Al': '#bfa6a6', 'Mg': '#8aff00', 'Ca': '#3dff00', 'Cd': '#ffd98f',
                  'Ag': '#c0c0c0', 'Na': '#ab5cf2', 'K': '#8f40d4', 'Li': '#cc80ff', 'Ga': '#c28f8f',
                  'In': '#a67573', 'Ln': '#70d4ff'}


@st.cache_resource(show_spinner='Loading the 15 trained CMoNet models...')
def models():
    """The 15 CMoNet models, loaded once per server process."""
    return core.load_models('cpu')


@st.cache_resource
def workdir():
    """Temporary folder of the session."""
    return core.new_workdir()


MAX_ATOMS = int(os.environ.get('CMONET_APP_MAX_ATOMS', 2000))  # memory of free hosting (about 2.7 GB)
MAX_FILES = 5
def num(v):
    """Two decimals with a true minus sign (U+2212)."""
    return f'{v:.2f}'.replace('-', '\u2212')


def start_over():
    """Clear the uploaded files and results."""
    st.session_state['round'] = st.session_state.get('round', 0) + 1
    st.session_state.pop('ran', None)


def model_name(n):
    """Readable name (split and seed) of a model folder."""
    m = re.search(r'_f(\d)_s(\d+)', n)
    return f'split {m.group(1)} · seed {m.group(2)}' if m else n


MEANING = {'Hydrophobic': 'weak affinity for water at low humidity',
           'Hydrophilic': 'strong affinity for water at low humidity'}


def run_one(name, data):
    """Checks, charges (if needed), graph, grid, and prediction of one CIF; cached by file content."""
    key = core.file_hash(data)
    cache = st.session_state.setdefault('results', {})
    if key in cache:                                   # same content, maybe another name: keep the name
        return dict(cache[key], file=name, entry=core.dataset_entry(name))
    work = Path(workdir())
    sid = f'{core.safe_id(name)}_{key[:6]}'
    cif = work / f'{sid}.cif'
    text = core.clean_cif(data.decode('utf-8', errors='replace'))
    cif.write_text(text)
    res = dict(file=name, id=sid, status='ok', charges='from the CIF', notes=[], entry=core.dataset_entry(name))
    try:
        n_atoms, notes = core.check_structure(text)
        res['notes'] = notes
        if any(n.startswith('partial occupancy') for n in notes):
            raise RuntimeError('this CIF has partial occupancy (disorder). Resolve the disorder and upload it again.')
        solvent = [n for n in notes if 'solvent' in n]
        if solvent:
            raise RuntimeError(f'{solvent[0].replace(", possibly guests or solvent", "")} found (likely solvent or guests). '
                               'Remove them and upload the solvent-free structure again.')
        if n_atoms > MAX_ATOMS:
            raise RuntimeError(f'{n_atoms:,} atoms in the unit cell. The web app takes up to {MAX_ATOMS:,}; '
                               'use predict.py from GitHub for larger cells.')
        if not core.charges_usable(text):
            if core.has_charges(text):
                res['notes'].append('charges in the CIF were incomplete or not neutral, so PACMAN was used')
            try:
                cif = core.assign_pacman(cif)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError('partial charges could not be assigned to this structure (PACMAN).') from e
            res['charges'] = 'PACMAN (assigned here)'
        try:
            stats = core.featurize(cif, sid, work)
            mean, std, each = core.predict(models(), [sid], work)[sid]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError('the model input could not be built from this structure.') from e
        names = [m[0] for m in models()]
        votes = int(sum(v >= core.THRESHOLD for v in each))
        res.update(cif=str(cif), grid=str(work / 'grids' / f'{sid}.npz'), log10_KH=mean, std=std, each=each,
                   names=names, n_atoms=stats['n_atoms'], votes=votes)
    except (RuntimeError, ValueError) as e:
        res.update(status=str(e)[:1].upper() + str(e)[1:])
    cache[key] = res
    return res


def verdict(res):
    """Class, colour, and agreement text of a finished result."""
    philic = res['log10_KH'] >= core.THRESHOLD
    agree = res['votes'] if philic else 15 - res['votes']
    label = 'Hydrophilic' if philic else 'Hydrophobic'
    borderline = agree <= 11 or abs(res['log10_KH'] - core.THRESHOLD) < res['std']
    return label, (BLUE if philic else ORANGE), agree, borderline


def cell_edges(lat):
    """The 12 edges of the unit cell as a 3D line trace."""
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ lat
    pairs = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    x, y, z = [], [], []
    for a, b in pairs:
        for arr, c in ((x, 0), (y, 1), (z, 2)):
            arr += [corners[a, c], corners[b, c], None]
    return go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color='#b6bcc4', width=1.5), hoverinfo='skip',
                        showlegend=False)


@st.cache_data(show_spinner='Processing… building the 3D potential')
def volume_data(grid_file):
    """Potential on a coarser grid for the 3D view, relative to its mean over the pore space."""
    x, y, z, phi, acc, lat = core.potential_volume(grid_file, spacing=0.4, max_points=60_000)  # lighter page
    pore = acc >= 0.5
    ref = float(phi[pore].mean()) if pore.any() else 0.0
    rel = np.where(pore, phi - ref, 0.0)           # potential relative to the pore mean; 0 in the framework
    f = lambda v: np.asarray(v, dtype=np.float32)  # smaller payload to the browser
    return f(x), f(y), f(z), f(rel), f(acc), ref


def atom_traces(res, atom_color):
    """Atoms (and unit cell) as 3D traces, colored by element or by partial charge."""
    xyz, sym, q, lat = core.structure_for_plot(res['cif'])
    if atom_color == 'Element':
        colors = [ELEMENT_COLORS.get(s, '#b0b0b0') for s in sym]
        marker = dict(size=3.8, color=colors, line=dict(color='#1f2937', width=0.5))
    else:
        ql = float(np.max(np.abs(q))) or 1.0
        marker = dict(size=3.8, color=q, colorscale='RdBu_r', cmin=-ql, cmax=ql, line=dict(color='#333', width=0.3),
                      colorbar=dict(title='q (e)', thickness=14, len=0.6, x=1.12))
    return [cell_edges(lat), go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode='markers', name='atoms', marker=marker,
        text=[f'{s}  q = {c:+.3f} e' for s, c in zip(sym, q)], hovertemplate='%{text}<extra></extra>')]


def bond_trace(xyz, sym):
    """Bonds between atoms closer than 1.25 x the sum of covalent radii (within the drawn cell)."""
    from pymatgen.analysis.local_env import CovalentRadius
    from scipy.spatial import cKDTree
    rad = np.array([CovalentRadius.radius.get(e, 1.5) for e in sym])
    pairs = cKDTree(xyz).query_pairs(3.2, output_type='ndarray')
    if len(pairs):
        d = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
        pairs = pairs[d < 1.25 * (rad[pairs[:, 0]] + rad[pairs[:, 1]])]
    x, y, z = [], [], []
    for a, b in pairs:
        x += [xyz[a, 0], xyz[b, 0], None]
        y += [xyz[a, 1], xyz[b, 1], None]
        z += [xyz[a, 2], xyz[b, 2], None]
    return go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color='#7b8591', width=4), hoverinfo='skip',
                        showlegend=False)


def structure_figure(res, bonds, atom_color, height=330):
    """3D view of the structure."""
    traces = atom_traces(res, atom_color)
    if bonds:
        xyz, sym, _, _ = core.structure_for_plot(res['cif'])
        traces.insert(1, bond_trace(xyz, sym))
    fig = go.Figure(traces)
    axis = dict(visible=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, paper_bgcolor='white',
                      scene=dict(aspectmode='data', xaxis=axis, yaxis=axis, zaxis=axis))
    return fig


def field_figure(res, mode, level, show_pore, show_atoms, atom_color, max_points, bonds=False):
    """3D view of the electrostatic potential (points or isosurface) with optional atoms."""
    traces = []
    if mode == 'Points':
        pts, phi, _, _ = core.potential_points(res['grid'], max_points)
        phi = phi - phi.mean()
        lim = float(np.percentile(np.abs(phi), 98)) or 1.0
        traces.append(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode='markers', name='potential',
            marker=dict(size=2.2, color=phi, colorscale='RdBu_r', cmin=-lim, cmax=lim, opacity=0.55,
                        colorbar=dict(title='Δφ (V)', thickness=14, len=0.6)),
            hovertemplate='Δφ = %{marker.color:.3f} V<extra></extra>'))
    else:
        x, y, z, rel, acc, _ = volume_data(res['grid'])
        lim = float(np.percentile(np.abs(rel[acc >= 0.5]), 99)) if (acc >= 0.5).any() else 1.0
        if mode == 'Isosurfaces':
            for sign, color in ((1, '#c0392b'), (-1, '#2166ac')):
                traces.append(go.Isosurface(
                    x=x, y=y, z=z, value=sign * rel, isomin=level, isomax=level, surface_count=1,
                    colorscale=[[0, color], [1, color]], showscale=False, opacity=0.75,
                    caps=dict(x_show=False, y_show=False, z_show=False),
                    name='+' if sign > 0 else '−', hoverinfo='skip'))
        else:
            traces.append(go.Volume(
                x=x, y=y, z=z, value=rel, isomin=-lim, isomax=lim, surface_count=17, opacity=0.25,
                colorscale='RdBu_r', cmin=-lim, cmax=lim,
                opacityscale=[[0, 1], [0.35, 0.15], [0.5, 0], [0.65, 0.15], [1, 1]],
                colorbar=dict(title='Δφ (V)', thickness=14, len=0.6),
                caps=dict(x_show=False, y_show=False, z_show=False), hoverinfo='skip'))
        if show_pore:
            traces.append(go.Isosurface(
                x=x, y=y, z=z, value=acc, isomin=0.5, isomax=0.5, surface_count=1,
                colorscale=[[0, '#9aa5b1'], [1, '#9aa5b1']], showscale=False, opacity=0.12,
                caps=dict(x_show=False, y_show=False, z_show=False), hoverinfo='skip'))
    if bonds:
        xyz, sym, _, _ = core.structure_for_plot(res['cif'])
        traces.append(bond_trace(xyz, sym))
    if show_atoms:
        traces += atom_traces(res, atom_color)
    else:
        traces.append(atom_traces(res, atom_color)[0])
    fig = go.Figure(traces)
    note = ('<span style="color:#c0392b"><b>red</b></span>: higher than the pore average · '
            '<span style="color:#2166ac"><b>blue</b></span>: lower · grey: pore surface') if mode == 'Isosurfaces' \
        else 'Colour: potential relative to the pore average (V)'
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=40, b=0), showlegend=False, font=dict(size=13, color=INK),
                      title=dict(text=note, font=dict(size=14, color=INK), x=0, xanchor='left'),
                      scene=dict(aspectmode='data', xaxis_title='x (Å)', yaxis_title='y (Å)', zaxis_title='z (Å)'))
    return fig


def slice_figure(res, axis, index):
    """Potential on one plane of the grid."""
    plane, n = core.potential_slice(res['grid'], axis, index)
    lim = float(np.nanpercentile(np.abs(plane), 98)) if np.isfinite(plane).any() else 1.0
    names = 'abc'
    other = [names[i] for i in range(3) if i != axis]
    fig = go.Figure(go.Heatmap(z=plane.T, colorscale='RdBu_r', zmin=-lim, zmax=lim,
                               colorbar=dict(title='Δφ (V)', thickness=14, len=0.8, x=1.02, tickfont=dict(size=13)),
                               hovertemplate=f'{other[0]} %{{x}}, {other[1]} %{{y}}: Δφ = %{{z:.3f}} V<extra></extra>'))
    fig.update_layout(margin=dict(l=0, r=0, t=64, b=0), plot_bgcolor='#d9d9d9',
                      title=dict(text=f'Δφ relative to the pore average<br><span style="font-size:13px">slice {index} of {n[axis]} along {names[axis]} · grey: framework</span>', font=dict(size=14, color=INK)),
                      font=dict(size=13, color=INK),
                      xaxis_title=f'grid point along cell axis {other[0]}', yaxis_title=f'grid point along cell axis {other[1]}')
    h, w = plane.T.shape
    side = 440                                          # plot area height (px); width follows the grid aspect
    fig.update_layout(width=int(min(880, max(380, side * w / h + 170))), height=side + 110)
    fig.update_xaxes(range=[-0.5, w - 0.5], constrain='domain', showgrid=False, tickfont=dict(size=13))
    fig.update_yaxes(range=[-0.5, h - 0.5], scaleanchor='x', constrain='domain', showgrid=False, tickfont=dict(size=13))
    return fig



def element_key(res):
    """HTML legend of the element colors."""
    _, sym, _, _ = core.structure_for_plot(res['cif'])
    order = sorted(set(sym), key=lambda e: (e not in ('C', 'H'), e != 'C', e))
    return ''.join(f'<span><i style="background:{ELEMENT_COLORS.get(e, "#b0b0b0")}"></i>{e}</span>' for e in order)


@st.fragment
def structure_panel(res):
    """Structure view; its toggles rerun only this panel."""
    bonds = st.session_state.get('mof_bonds', True)        # chart first, toggles below: no layout jump
    charge = st.session_state.get('mof_charge', False)
    st.plotly_chart(structure_figure(res, bonds, 'Partial charge' if charge else 'Element', height=300),
                    width='stretch', config={'displayModeBar': False}, key='mof_chart')
    key = '<span>Colour: partial charge (e), red + / blue −</span>' if charge else element_key(res)
    st.markdown(f'<div class="cm-elem">{key}</div>', unsafe_allow_html=True)   # same height either way: no jump
    with st.container(horizontal=True, horizontal_alignment='center', gap='large'):
        st.toggle('Bonds', True, key='mof_bonds')
        st.toggle('Charge colours', False, key='mof_charge')


@st.fragment
def potential_panel(res):
    """Potential views; drawn only on request (the 3D view is several MB)."""
    t3d, tslice = st.tabs(['3D', 'Slice'])
    with t3d:
        if st.toggle('Show 3D view (may take a few seconds)', False, key='pot_show'):
            x, y, z, rel, acc, ref = volume_data(res['grid'])
            pore_vals = np.abs(rel[acc >= 0.5])
            top = float(np.percentile(pore_vals, 99)) if pore_vals.size else 0.1
            with st.container(horizontal=True, vertical_alignment='center', gap='large'):
                mode = st.radio('View', ['Isosurfaces', 'Volume'], horizontal=True, label_visibility='collapsed',
                                key='pot_mode')
                show_atoms = st.toggle('Atoms', True, key='pot_atoms')
                show_bonds = st.toggle('Bonds', True, key='pot_bonds')
            level = st.slider('Isosurface level |Δφ| (V)', 0.0, round(max(top, 0.02), 3),
                              round(float(np.percentile(pore_vals, 80)) if pore_vals.size else 0.05, 3),
                              step=0.005, disabled=mode != 'Isosurfaces')
            with st.spinner('Processing… drawing the 3D potential'):
                fig3d = field_figure(res, mode, level, True, show_atoms, 'Element', 0, show_bonds)
                st.plotly_chart(fig3d, width='stretch', key='pot3d')
            st.markdown(f'<div class="cm-elem">{element_key(res) if show_atoms else ""}</div>',
                        unsafe_allow_html=True)                 # always drawn: no layout jump
    with tslice:
        n = np.load(res['grid'])['n']
        a, b = st.columns([1, 3])
        axis = 'abc'.index(a.radio('Normal to', ['a', 'b', 'c'], index=2, horizontal=True))
        index = b.slider('Plane', 0, int(n[axis]) - 1, int(n[axis]) // 2)
        st.plotly_chart(slice_figure(res, axis, index), width='content')


# --------------------------------------------------------------- page
import base64  # noqa: E402

ASSETS = Path(__file__).resolve().parent / 'assets'
BANNER = base64.b64encode((ASSETS / 'banner_small.png').read_bytes()).decode()
st.markdown(f'''<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], footer {{display: none !important;}}
.block-container {{max-width: 940px; padding-top: 2.4rem; padding-bottom: 2rem;}}
.cm-head {{display:flex; align-items:center; justify-content:space-between; gap:18px;}}
.cm-head img {{height:84px; width:auto; border-radius:10px;}}
@media (max-width: 640px) {{ .cm-head img {{display:none;}} }}
.cm-info span {{white-space:nowrap; margin-right:14px;}}
.cm-legend {{display:flex; align-items:center; justify-content:center; gap:6px; font-size:13px; color:#374151;
  margin:-6px 0 4px 0;}}
.cm-legend span {{margin-right:14px;}}
.cm-legend span:last-child {{margin-right:0;}}
.st-key-csv_dl button, .st-key-restart button {{min-height:42px; height:42px; padding:0 18px; border-radius:8px;
  border:1.5px solid {INK}; background:white; color:{INK};}}
.st-key-csv_dl button p, .st-key-restart button p {{font-size:15px; font-weight:600;}}
.st-key-csv_dl button:hover, .st-key-restart button:hover {{background:#f3f4f6; border-color:{BLUE}; color:{BLUE};}}
.st-key-csv_dl button span[data-testid="stIconMaterial"], .st-key-restart button span[data-testid="stIconMaterial"]
  {{font-size:20px;}}
.cm-title {{font-size:2.4rem; font-weight:750; color:{INK}; line-height:1.0;}}
.cm-sub {{font-size:1.08rem; color:{MUTED}; margin-top:4px;}}
.cm-sub b {{color:{INK};}}
.cm-tag {{font-size:1.25rem; font-weight:600; color:{INK}; margin:18px 0 10px 0;}}
.cm-file {{font-size:0.85rem; color:{MUTED}; word-break:break-all;}}
.cm-name {{font-size:1.02rem; font-weight:600; color:{INK}; word-break:break-all;}}
.cm-elem {{display:flex; flex-wrap:wrap; justify-content:center; gap:4px 14px; font-size:13px; color:#374151; margin:-4px 0 6px 0; min-height:20px;}}
.cm-elem i {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; border:0.5px solid #1f2937; vertical-align:-1px;}}
.cm-class {{font-size:2.1rem; font-weight:750; line-height:1.15; margin-top:2px;}}
.cm-value {{font-size:1.3rem; color:{INK}; margin-top:2px;}}
.cm-value span {{color:{MUTED}; font-size:0.8em;}}
.cm-chip {{display:inline-block; font-size:0.92rem; padding:3px 11px; border-radius:999px; background:#f3f4f6;
  color:{INK}; margin:10px 6px 0 0;}}
.cm-line {{font-size:1rem; margin-top:8px;}}
.cm-mean {{font-size:1.05rem; color:{INK}; margin-top:2px;}}
.cm-note {{font-size:0.98rem; color:{INK}; margin-top:6px;}}
[data-testid="stWidgetLabel"] p {{font-size:1.02rem !important; font-weight:600;}}
[data-testid="stExpander"] summary p {{font-size:1.06rem !important; font-weight:600; color:{INK};}}
[data-testid="stTab"] p {{font-size:0.98rem !important;}}
[data-testid="stCheckbox"] label p, [data-testid="stRadio"] [role="radiogroup"] label p {{font-size:1rem !important; font-weight:500 !important; color:{INK};}}
.cm-warn {{color:#92400e; font-weight:600;}}
.cm-info {{color:#1e3a5f;}}
.cm-foot {{font-size:0.84rem; color:{MUTED}; border-top:1px solid {LINE}; margin-top:32px; padding-top:12px;
  line-height:1.7;}}
.cm-foot a {{color:{MUTED};}}
</style>
<div class="cm-head"><div>
<div class="cm-title">CMoNet</div>
<div class="cm-sub"><b>C</b>harge-aware <b>M</b>ulti-m<b>o</b>dal neural <b>Net</b>work</div></div>
<img src="data:image/png;base64,{BANNER}" alt="CMoNet"/></div>
<div class="cm-tag">Hydrophilic or hydrophobic? Predict it for a MOF from its CIF.</div>
''', unsafe_allow_html=True)

# Well-known MOFs from CoRE MOF 2024 (unmodified CIFs); class = CoRE MOF 2024 simulated label (log10 K_H vs -3)
_EX = Path(__file__).resolve().parent / 'examples'
_NAMES = dict(pd.read_csv(_EX / 'names.csv').values)
EXAMPLES = sorted(_EX.glob('*.cif'), key=lambda p: (core.dataset_entry(p.name)['log10_KH_sim'] >= core.THRESHOLD,
                                                       _NAMES.get(p.stem, p.stem)))


def example_label(p):
    """Name and database class of an example structure."""
    e = core.dataset_entry(p.name)
    kind = 'hydrophilic' if e and e['log10_KH_sim'] >= core.THRESHOLD else 'hydrophobic'
    return f'{_NAMES.get(p.stem, p.stem)} ({kind})'


def footer():
    """Citation, links and license at the bottom of the page."""
    st.markdown(
        '<div class="cm-foot">Sunghyun Yoon, Juhwan Noh, Yongchul G. Chung. Framework Charges Inform Deep Learning '
        'of Metal–Organic Framework Hydrophobicity through the Pore Electrostatic Potential. '
        'Submitted to <i>Journal of Chemical Information and Modeling</i>.<br>'
        '<a href="https://github.com/Chung-Research-Group/CMoNet">GitHub</a> · '
        '<a href="https://github.com/Chung-Research-Group/CMoNet/blob/main/LICENSE">MIT License</a> '
        '(includes code adapted from CGCNN, MIT) · © 2026 Sunghyun Yoon, Yongchul G. Chung<br>'
        'Training data and examples: CoRE MOF 2024, G. Zhao et al., <i>Matter</i> 2025 '
        '(<a href="https://doi.org/10.1016/j.matt.2025.102140">paper</a>, '
        '<a href="https://doi.org/10.5281/zenodo.15055758">data</a>), '
        '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; example CIFs unmodified<br>'
        'Charges: PACMAN, G. Zhao and Y. G. Chung, <i>J. Chem. Theory Comput.</i> 2024 '
        '(<a href="https://doi.org/10.1021/acs.jctc.4c00434">paper</a>)<br>'
        'Model estimates, not measurements; provided as is, without warranty. Uploaded files stay on the app server '
        'until it restarts, so do not upload confidential files.</div>',
        unsafe_allow_html=True)


with st.container(border=True):
    c_up, c_ex = st.columns([3, 2], gap='medium')
    rnd = st.session_state.setdefault('round', 0)       # bumped by "Start over" to clear the inputs
    files = c_up.file_uploader('Upload your CIF files here (up to 5)', type=['cif'], accept_multiple_files=True,
                               help='Drag files into the box, or click Upload. One MOF per file.', key=f'up{rnd}')
    inputs = [(f.name, f.getvalue()) for f in files or []]
    labels = {example_label(p): p for p in EXAMPLES}
    pick = c_ex.selectbox('No file? Try an example', ['—'] + list(labels), disabled=bool(inputs),
                          help='Remove the uploaded files to use an example.', key=f'ex{rnd}')
    if not inputs and pick != '—':
        inputs = [(labels[pick].name, labels[pick].read_bytes())]
    if len(inputs) > MAX_FILES:
        st.warning(f'Only the first {MAX_FILES} files are used.')
        inputs = inputs[:MAX_FILES]
    h, b = st.columns([3, 1])
    h.markdown('<div class="cm-note"><b>Remove solvent first</b> — the model was trained on solvent-free (ASR) '
               'structures.<br>No charges in the file? We add them for you (PACMAN).</div>', unsafe_allow_html=True)
    clicked = b.button('Predict', type='primary', disabled=not inputs, width='stretch')

signature = tuple(core.file_hash(d) for _, d in inputs)
if clicked:
    st.session_state['ran'] = signature
if not inputs or st.session_state.get('ran') != signature:
    footer()
    st.stop()

results = []
bar = st.progress(0.0, text='Starting')
for k, (name, data) in enumerate(inputs):
    bar.progress(k / len(inputs), text=f'Predicting {name} ({k + 1}/{len(inputs)}), usually under a minute')
    r = run_one(name, data)
    stem = Path(name).stem
    if stem in _NAMES:                                     # examples: show the common name
        r = dict(r, file=f'{_NAMES[stem]} ({stem})')
    results.append(r)
bar.empty()
ok = [r for r in results if r['status'] == 'ok']
for r in results:
    if r['status'] != 'ok':
        st.error(f'{r["file"]}: {r["status"]}')
if not ok:
    footer()
    st.stop()

def short_notes(r):
    """Short warnings of one result for the results table."""
    out = []
    if verdict(r)[3]:
        out.append('borderline')
    if any('solvent' in n for n in r['notes']):
        out.append('possible solvent')
    if any('PACMAN was used' in n for n in r['notes']):
        out.append('CIF charges replaced')
    if r['entry']:
        out.append('in training data')
    return ', '.join(out)


def csv_rows(results):
    """Rows of the downloadable results table."""
    rows = []
    for r in results:
        if r['status'] != 'ok':
            rows.append({'Structure': r['file'], 'Prediction': '', 'log10 K_H (mmol/g/Pa)': None,
                         'Model spread (std)': None, 'Models agreeing': '', 'Charges': '', 'Notes': r['status']})
            continue
        label, _, agree, _ = verdict(r)
        rows.append({'Structure': r['file'], 'Prediction': label, 'log10 K_H (mmol/g/Pa)': round(r['log10_KH'], 3),
                     'Model spread (std)': round(r['std'], 3), 'Models agreeing': f'{agree}/15',
                     'Charges': r['charges'], 'Notes': short_notes(r)})
    return pd.DataFrame(rows)


table = csv_rows(results)
if len(results) > 1:
    shown = table[[bool(x) for x in table['Prediction']]].drop(columns=['Charges']).copy()
    shown['log10 K_H (mmol/g/Pa)'] = shown['log10 K_H (mmol/g/Pa)'].map(num)
    shown['Model spread (std)'] = shown['Model spread (std)'].map(lambda v: f'{v:.2f}')
    st.dataframe(shown, hide_index=True, width='stretch')
    pick = st.selectbox('Show details for', range(len(ok)), format_func=lambda i: ok[i]['file'])
    res = ok[pick]
else:
    res = ok[0]

# --- result
label, color, agree, borderline = verdict(res)
lines = []
if borderline:
    lines.append('<div class="cm-line cm-warn">⚠ Borderline: near −3 or the models disagree</div>')
if res['notes']:
    lines.append('<div class="cm-line cm-warn">⚠ ' + '; '.join(res['notes']).capitalize() + '</div>')
e = res['entry']
if e:
    lines.append('<div class="cm-line cm-info">ⓘ This MOF was in the training data, so this is not a test on a new MOF</div>')
with st.expander(f'Pore electrostatic potential · {res["file"]}'):
    potential_panel(res)

with st.container(border=True):
    left, right = st.columns([1.1, 1], gap='medium')
    left.markdown(
        f'<div class="cm-name">{res["file"]}</div>'
        f'<div class="cm-class" style="color:{color}">{label}</div>'
        f'<div class="cm-mean">{MEANING[label]}</div>'
        f'<div class="cm-value">Predicted log<sub>10</sub> K<sub>H</sub>: <b>{num(res["log10_KH"])}</b> '
        f'<span>(K<sub>H</sub> in mmol g<sup>−1</sup> Pa<sup>−1</sup>)</span></div>'
        f'<div class="cm-file">spread across the 15 models: ±{res["std"]:.2f} (not an error bar)</div>'
        f'<span class="cm-chip">{agree}/15 models agree</span><span class="cm-chip">charges: {res["charges"]}</span>'
        + ''.join(lines), unsafe_allow_html=True)

    each = np.asarray(res['each'])
    lo, hi = min(-7.0, float(each.min()) - 0.5), max(1.0, float(each.max()) + 0.5)
    fig = go.Figure()
    fig.add_vrect(x0=lo, x1=core.THRESHOLD, fillcolor='#FDEBD8', opacity=1, line_width=0, layer='below')
    fig.add_vrect(x0=core.THRESHOLD, x1=hi, fillcolor='#E3EDFB', opacity=1, line_width=0, layer='below')
    fig.add_vline(x=core.THRESHOLD, line=dict(color=INK, width=2, dash='4px,3px'))
    fig.add_trace(go.Scatter(x=each, y=np.zeros_like(each), mode='markers', hovertemplate='one model: %{x:.2f}<extra></extra>',
                             marker=dict(size=7, color='#6b7280', opacity=0.75)))
    fig.add_trace(go.Scatter(x=[res['log10_KH']], y=[0], mode='markers', hovertemplate='average: %{x:.2f}<extra></extra>',
                             marker=dict(size=12, color=color, symbol='diamond', line=dict(color='white', width=1.5))))
    fig.add_annotation(x=lo + 0.12, y=0.78, text='<b>hydrophobic</b>', showarrow=False, xanchor='left',
                       font=dict(size=14, color='#C2410C'))
    fig.add_annotation(x=hi - 0.12, y=0.78, text='<b>hydrophilic</b>', showarrow=False, xanchor='right',
                       font=dict(size=14, color='#1D4ED8'))
    fig.add_annotation(x=core.THRESHOLD, y=1.0, text='<b>threshold −3</b>', showarrow=False, yanchor='bottom',
                       font=dict(size=14, color=INK), bgcolor='white')
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=26, b=4), plot_bgcolor='white', paper_bgcolor='white',
                      showlegend=False,
                      yaxis=dict(visible=False, range=[-0.9, 1.0], fixedrange=True),
                      xaxis=dict(range=[lo, hi], showgrid=False, zeroline=False, fixedrange=True,
                                 showline=True, linecolor=INK, linewidth=2, ticks='outside', tickcolor=INK, tickwidth=1.6,
                                 ticklen=6, tickfont=dict(size=15, color=INK), dtick=1,
                                 title=dict(text='Predicted log<sub>10</sub> K<sub>H</sub> (mmol g<sup>−1</sup> Pa<sup>−1</sup>)',
                                            font=dict(size=15, color=INK), standoff=8)))
    left.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    left.markdown(
        '<div class="cm-legend">'
        '<svg width="8" height="8"><circle cx="4" cy="4" r="3.5" fill="#6b7280"/></svg><span>each of the 15 models</span>'
        f'<svg width="12" height="12"><rect x="2.5" y="2.5" width="7" height="7" fill="{color}" '
        'transform="rotate(45 6 6)"/></svg><span>average</span></div>', unsafe_allow_html=True)
    with left, st.container(horizontal=True, gap='small'):
        st.download_button('Download CSV' if len(results) == 1 else f'Download CSV (all {len(results)} files)',
                           table.to_csv(index=False).encode('utf-8-sig'), 'cmonet_predictions.csv', 'text/csv',
                           key='csv_dl', icon=':material/download:')
        st.button('Return to start', icon=':material/arrow_back:', on_click=start_over, key='restart',
                  help='Clear the files and results and go back to the start page')

    with right:
        structure_panel(res)


with st.expander('15 model predictions'):
    st.dataframe(pd.DataFrame({'Model': [model_name(n) for n in res['names']],
                               'log10 K_H (mmol/g/Pa)': [num(v) for v in res['each']]}), hide_index=True)

footer()
