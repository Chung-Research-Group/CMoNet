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
    return core.load_models('cpu')


@st.cache_resource
def workdir():
    return core.new_workdir()


MAX_ATOMS = int(os.environ.get('CMONET_APP_MAX_ATOMS', 2000))  # memory of free hosting (about 2.7 GB)
MAX_FILES = 5
def num(v):
    """Two decimals with a true minus sign (U+2212)."""
    return f'{v:.2f}'.replace('-', '\u2212')


MEANING = {'Hydrophobic': 'weak affinity for water at low humidity',
           'Hydrophilic': 'strong affinity for water at low humidity'}


def run_one(name, data):
    """Checks, charges (if needed), graph, grid, and prediction of one CIF; cached by file content."""
    key = core.file_hash(data)
    cache = st.session_state.setdefault('results', {})
    if key in cache:
        return cache[key]
    work = Path(workdir())
    sid = f'{core.safe_id(name)}_{key[:6]}'
    cif = work / f'{sid}.cif'
    cif.write_bytes(data)
    text = data.decode('utf-8', errors='replace')
    res = dict(file=name, id=sid, status='ok', charges='from the CIF', notes=[], entry=core.dataset_entry(name))
    try:
        n_atoms, notes = core.check_structure(text)
        res['notes'] = notes
        if any(n.startswith('partial occupancy') for n in notes):
            raise RuntimeError('this CIF has partial occupancy (disorder). Resolve the disorder and upload it again.')
        if n_atoms > MAX_ATOMS:
            raise RuntimeError(f'{n_atoms:,} atoms in the unit cell. The web app takes up to {MAX_ATOMS:,}; '
                               'use predict.py from GitHub for larger cells.')
        if not core.has_charges(text):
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


def unseen(res):
    """Mean prediction of the models that did not train on this structure (dataset structures only)."""
    e = res['entry']
    if not e:
        return None
    v = [p for n, p in zip(res['names'], res['each']) if f'_f{e["test_split"]}_' in n]
    return float(np.mean(v)) if v else None


def cell_edges(lat):
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ lat
    pairs = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    x, y, z = [], [], []
    for a, b in pairs:
        for arr, c in ((x, 0), (y, 1), (z, 2)):
            arr += [corners[a, c], corners[b, c], None]
    return go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color='#888', width=2), hoverinfo='skip',
                        showlegend=False)


@st.cache_data(show_spinner='Building the 3D potential...')
def volume_data(grid_file):
    x, y, z, phi, acc, lat = core.potential_volume(grid_file)
    pore = acc >= 0.5
    ref = float(phi[pore].mean()) if pore.any() else 0.0
    rel = np.where(pore, phi - ref, 0.0)           # potential relative to the pore mean; 0 in the framework
    f = lambda v: np.asarray(v, dtype=np.float32)  # smaller payload to the browser
    return f(x), f(y), f(z), f(rel), f(acc), ref


def atom_traces(res, atom_color):
    xyz, sym, q, lat = core.structure_for_plot(res['cif'])
    if atom_color == 'Element':
        colors = [ELEMENT_COLORS.get(s, '#b0b0b0') for s in sym]
        marker = dict(size=3.2, color=colors, line=dict(color='#333', width=0.3))
    else:
        ql = float(np.max(np.abs(q))) or 1.0
        marker = dict(size=3.2, color=q, colorscale='RdBu_r', cmin=-ql, cmax=ql, line=dict(color='#333', width=0.3),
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
    plane, n = core.potential_slice(res['grid'], axis, index)
    lim = float(np.nanpercentile(np.abs(plane), 98)) if np.isfinite(plane).any() else 1.0
    names = 'abc'
    other = [names[i] for i in range(3) if i != axis]
    fig = go.Figure(go.Heatmap(z=plane.T, colorscale='RdBu_r', zmin=-lim, zmax=lim,
                               colorbar=dict(title='Potential φ (V)', thickness=14),
                               hovertemplate=f'{other[0]} %{{x}}, {other[1]} %{{y}}: φ = %{{z:.3f}} V<extra></extra>'))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor='#d9d9d9',
                      title=dict(text=f'Slice {index} of {n[axis]} along {names[axis]}  ·  grey = framework (no water access)', font=dict(size=14, color=INK)),
                      font=dict(size=13, color=INK),
                      xaxis_title=f'grid point along cell axis {other[0]}', yaxis_title=f'grid point along cell axis {other[1]}')
    h, w = plane.T.shape
    fig.update_xaxes(range=[-0.5, w - 0.5], constrain='domain', showgrid=False)
    fig.update_yaxes(range=[-0.5, h - 0.5], scaleanchor='x', constrain='domain', showgrid=False)
    return fig



@st.fragment
def structure_panel(res):
    """Structure view; its toggles rerun only this panel."""
    bonds = st.session_state.get('mof_bonds', True)        # chart first, toggles below: no layout jump
    charge = st.session_state.get('mof_charge', False)
    st.plotly_chart(structure_figure(res, bonds, 'Partial charge' if charge else 'Element', height=300),
                    width='stretch', config={'displayModeBar': False}, key='mof_chart')
    t1, t2 = st.columns(2)
    t1.toggle('Bonds', True, key='mof_bonds')
    t2.toggle('Charge colours', False, key='mof_charge')


@st.fragment
def potential_panel(res):
    """Potential views; drawn only on request (the 3D view is several MB)."""
    t3d, tslice = st.tabs(['3D', 'Slice'])
    with t3d:
        if st.toggle('Show 3D view (may take a few seconds)', False, key='pot_show'):
            x, y, z, rel, acc, ref = volume_data(res['grid'])
            pore_vals = np.abs(rel[acc >= 0.5])
            top = float(np.percentile(pore_vals, 99)) if pore_vals.size else 0.1
            a, b, c = st.columns([1.2, 2, 1.4])
            mode = a.radio('View', ['Isosurfaces', 'Volume'], label_visibility='collapsed')
            level = b.slider('|Δφ| (V)', 0.0, round(max(top, 0.02), 3),
                             round(float(np.percentile(pore_vals, 80)) if pore_vals.size else 0.05, 3),
                             step=0.005, disabled=mode != 'Isosurfaces')
            show_atoms = c.toggle('Atoms', True, key='pot_atoms')
            show_bonds = c.toggle('Bonds', True, key='pot_bonds')
            st.plotly_chart(field_figure(res, mode, level, True, show_atoms, 'Element', 0, show_bonds),
                            width='stretch')
    with tslice:
        n = np.load(res['grid'])['n']
        a, b = st.columns([1, 3])
        axis = 'abc'.index(a.radio('Normal to', ['a', 'b', 'c'], index=2, horizontal=True))
        index = b.slider('Plane', 0, int(n[axis]) - 1, int(n[axis]) // 2)
        st.plotly_chart(slice_figure(res, axis, index), width='stretch')


# ---------------------------------------------------------------- page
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
.cm-title {{font-size:2.4rem; font-weight:750; color:{INK}; line-height:1.0;}}
.cm-sub {{font-size:1.08rem; color:{MUTED}; margin-top:4px;}}
.cm-sub b {{color:{INK};}}
.cm-tag {{font-size:1.25rem; font-weight:600; color:{INK}; margin:18px 0 10px 0;}}
.cm-file {{font-size:0.85rem; color:{MUTED}; word-break:break-all;}}
.cm-class {{font-size:2.1rem; font-weight:750; line-height:1.15; margin-top:2px;}}
.cm-value {{font-size:1.3rem; color:{INK}; margin-top:2px;}}
.cm-value span {{color:{MUTED}; font-size:0.8em;}}
.cm-chip {{display:inline-block; font-size:0.92rem; padding:3px 11px; border-radius:999px; background:#f3f4f6;
  color:{INK}; margin:10px 6px 0 0;}}
.cm-line {{font-size:1rem; margin-top:8px;}}
.cm-mean {{font-size:1.05rem; color:{INK}; margin-top:2px;}}
.cm-note {{font-size:0.98rem; color:{INK}; margin-top:6px;}}
[data-testid="stWidgetLabel"] p {{font-size:1.02rem !important; font-weight:600;}}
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

EXAMPLES = sorted((core.ROOT / 'examples' / 'cifs').glob('*.cif'))


def example_label(p):
    m = re.match(r'\d{4}\[(.+?)\]\[(.+?)\]', p.stem)
    return f'{m.group(1)} · {m.group(2)} — {p.stem}' if m else p.stem


def footer():
    st.markdown(
        '<div class="cm-foot">Sunghyun Yoon, Juhwan Noh, Yongchul G. Chung. Framework Charges Inform Deep Learning '
        'of Metal–Organic Framework Hydrophobicity through the Pore Electrostatic Potential. '
        'Submitted to <i>Journal of Chemical Information and Modeling</i>.<br>'
        '<a href="https://github.com/Chung-Research-Group/CMoNet">GitHub</a> · MIT License · '
        '© 2026 Sunghyun Yoon, Yongchul G. Chung<br>'
        'Examples: CoRE MOF 2024 (<a href="https://doi.org/10.5281/zenodo.15055758">CC BY 4.0</a>) · '
        'Charges: PACMAN · Model estimates, not measurements · Do not upload confidential files</div>',
        unsafe_allow_html=True)


with st.container(border=True):
    c_up, c_ex = st.columns([3, 2], gap='medium')
    files = c_up.file_uploader('Upload your CIF files here (up to 5)', type=['cif'], accept_multiple_files=True,
                               help='Drag files into the box, or click Browse files. One MOF per file.')
    inputs = [(f.name, f.getvalue()) for f in files or []]
    labels = {example_label(p): p for p in EXAMPLES}
    pick = c_ex.selectbox('No file? Try an example', ['—'] + list(labels), disabled=bool(inputs),
                       help='Remove the uploaded files to use an example.')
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
    results.append(run_one(name, data))
bar.empty()
ok = [r for r in results if r['status'] == 'ok']
for r in results:
    if r['status'] != 'ok':
        st.error(f'{r["file"]}: {r["status"]}')
if not ok:
    footer()
    st.stop()

if len(results) > 1:
    rows = []
    for r in ok:
        label, _, agree, borderline = verdict(r)
        rows.append({'Structure': r['file'], 'Prediction': label + (' (borderline)' if borderline else ''),
                     'log10 K_H (mmol/g/Pa)': round(r['log10_KH'], 2), 'Model spread (std)': round(r['std'], 2), 'Models agreeing': f'{agree}/15'})
    table = pd.DataFrame(rows)
    shown = table.copy()
    shown[shown.columns[2]] = shown[shown.columns[2]].map(num)   # true minus sign on screen; CSV stays numeric
    st.dataframe(shown, hide_index=True, width='stretch')
    res = next(r for r in ok if r['file'] == st.selectbox('Show details for', [r['file'] for r in ok]))
else:
    res = ok[0]
    table = None

# ---- result
label, color, agree, borderline = verdict(res)
lines = []
if borderline:
    lines.append('<div class="cm-line cm-warn">⚠ Borderline: close to the threshold</div>')
if res['notes']:
    lines.append('<div class="cm-line cm-warn">⚠ ' + '; '.join(res['notes']).capitalize() +
                 ' — remove them and run again</div>')
e = res['entry']
if e:
    u = unseen(res)
    lines.append(f'<div class="cm-line cm-info"><b>ⓘ This MOF is in the training data</b><br>'
                 f'<span>Simulated: <b>{num(e["log10_KH_sim"])}</b></span>'
                 f'<span>Models that never saw it: <b>{num(u)}</b></span></div>')
with st.container(border=True):
    left, right = st.columns([1.1, 1], gap='medium')
    left.markdown(
        f'<div class="cm-file">{res["file"]}</div>'
        f'<div class="cm-class" style="color:{color}">{label}</div>'
        f'<div class="cm-mean">{MEANING[label]}</div>'
        f'<div class="cm-value">log<sub>10</sub> K<sub>H</sub> <b>{num(res["log10_KH"])}</b> ± {res["std"]:.2f} '
        f'<span>mmol g<sup>−1</sup> Pa<sup>−1</sup></span></div>'
        f'<span class="cm-chip">{agree}/15 models agree</span><span class="cm-chip">charges: {res["charges"]}</span>'
        + ''.join(lines), unsafe_allow_html=True)

    each = np.asarray(res['each'])
    lo, hi = min(-7.0, float(each.min()) - 0.5), max(1.0, float(each.max()) + 0.5)
    fig = go.Figure()
    fig.add_vrect(x0=lo, x1=core.THRESHOLD, fillcolor=ORANGE, opacity=0.08, line_width=0)
    fig.add_vrect(x0=core.THRESHOLD, x1=hi, fillcolor=BLUE, opacity=0.08, line_width=0)
    fig.add_vline(x=core.THRESHOLD, line=dict(color=INK, width=1.2, dash='dash'))
    fig.add_trace(go.Scatter(x=each, y=np.zeros_like(each), mode='markers', name='each model (15)',
                             hovertemplate='one model: %{x:.2f}<extra></extra>',
                             marker=dict(size=8, color='#9ca3af', opacity=0.8)))
    fig.add_trace(go.Scatter(x=[res['log10_KH']], y=[0], mode='markers', name='average',
                             hovertemplate='average: %{x:.2f}<extra></extra>',
                             marker=dict(size=16, color=color, symbol='diamond', line=dict(color='white', width=1))))
    if e:
        fig.add_trace(go.Scatter(x=[e['log10_KH_sim']], y=[0], mode='markers', name='simulated (GCMC)',
                                 marker=dict(size=11, color=INK, symbol='x'),
                                 hovertemplate='simulated: %{x:.2f}<extra></extra>'))
    fig.add_annotation(x=lo + 0.1, y=0.85, text='<b>hydrophobic</b>', showarrow=False, xanchor='left',
                       font=dict(size=13, color=ORANGE))
    fig.add_annotation(x=hi - 0.1, y=0.85, text='<b>hydrophilic</b>', showarrow=False, xanchor='right',
                       font=dict(size=13, color=BLUE))
    fig.add_annotation(x=core.THRESHOLD + 0.08, y=-0.8, text='threshold −3', showarrow=False, xanchor='left',
                       font=dict(size=11, color=INK))
    fig.update_layout(height=215, margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor='white', paper_bgcolor='white',
                      showlegend=True,
                      legend=dict(orientation='h', x=0, y=-0.62, xanchor='left', yanchor='top',
                                  font=dict(size=12, color=INK)),
                      yaxis=dict(visible=False, range=[-1.05, 1.15], fixedrange=True),
                      xaxis=dict(range=[lo, hi], showgrid=False, zeroline=False, fixedrange=True,
                                 showline=True, linecolor=LINE, ticks='outside', tickcolor=LINE,
                                 tickfont=dict(size=13, color=INK), dtick=1,
                                 title=dict(text='Predicted log<sub>10</sub> K<sub>H</sub> (mmol g<sup>−1</sup> Pa<sup>−1</sup>)',
                                            font=dict(size=14, color=INK), standoff=6)))
    left.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

    with right:
        structure_panel(res)

csv = table if table is not None else pd.DataFrame([{'Structure': res['file'], 'Prediction': label,
                                                      'log10 K_H (mmol/g/Pa)': round(res['log10_KH'], 3),
                                                      'Model spread (std)': round(res['std'], 3), 'Models agreeing': f'{agree}/15'}])
st.download_button('Download CSV', csv.to_csv(index=False).encode('utf-8-sig'), 'cmonet_predictions.csv', 'text/csv')

with st.expander('Pore electrostatic potential'):
    potential_panel(res)

with st.expander('15 model predictions'):
    st.dataframe(pd.DataFrame({'model': res['names'], 'log10 K_H': np.round(res['each'], 3)}), hide_index=True)

footer()
