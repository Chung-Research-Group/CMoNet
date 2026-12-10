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

st.set_page_config(page_title='CMoNet', page_icon=str(Path(__file__).resolve().parent / 'assets' / 'icon.png'),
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
    return x, y, z, rel, acc, ref


def atom_traces(res, atom_color):
    xyz, sym, q, lat = core.structure_for_plot(res['cif'])
    if atom_color == 'Element':
        colors = [ELEMENT_COLORS.get(s, '#b0b0b0') for s in sym]
        marker = dict(size=5, color=colors, line=dict(color='#333', width=0.5))
    else:
        ql = float(np.max(np.abs(q))) or 1.0
        marker = dict(size=5, color=q, colorscale='RdBu_r', cmin=-ql, cmax=ql, line=dict(color='#333', width=0.5),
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
    return go.Scatter3d(x=x, y=y, z=z, mode='lines', line=dict(color='#9aa3ad', width=3), hoverinfo='skip',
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
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                      scene=dict(aspectmode='data', xaxis_title='x (Å)', yaxis_title='y (Å)', zaxis_title='z (Å)'))
    return fig


def slice_figure(res, axis, index):
    plane, n = core.potential_slice(res['grid'], axis, index)
    lim = float(np.nanpercentile(np.abs(plane), 98)) if np.isfinite(plane).any() else 1.0
    names = 'abc'
    other = [names[i] for i in range(3) if i != axis]
    fig = go.Figure(go.Heatmap(z=plane.T, colorscale='RdBu_r', zmin=-lim, zmax=lim,
                               colorbar=dict(title='φ (V)', thickness=14),
                               hovertemplate=f'{other[0]} %{{x}}, {other[1]} %{{y}}: φ = %{{z:.3f}} V<extra></extra>'))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor='#d9d9d9',
                      title=f'plane {names[axis]} = {index}/{n[axis]} (grey: framework, not accessible)',
                      xaxis_title=f'grid index along {other[0]}', yaxis_title=f'grid index along {other[1]}')
    h, w = plane.T.shape
    fig.update_xaxes(range=[-0.5, w - 0.5], constrain='domain', showgrid=False)
    fig.update_yaxes(range=[-0.5, h - 0.5], scaleanchor='x', constrain='domain', showgrid=False)
    return fig


# ---------------------------------------------------------------- page
ASSETS = Path(__file__).resolve().parent / 'assets'
st.markdown(f'''<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], footer {{display: none !important;}}
.block-container {{max-width: 980px; padding-top: 2.2rem; padding-bottom: 2rem;}}
.cm-head {{display:flex; align-items:center; gap:16px; margin-bottom:4px;}}
.cm-head svg {{width:58px; height:58px; flex:none;}}
.cm-title {{font-size:2.3rem; font-weight:750; color:{INK}; line-height:1.05; letter-spacing:-0.01em;}}
.cm-sub {{font-size:1.02rem; color:{MUTED}; margin-top:2px;}}
.cm-sub b {{color:{INK};}}
.cm-lead {{font-size:1.05rem; color:{INK}; margin:14px 0 8px 0;}}
.cm-card {{border:1px solid {LINE}; border-radius:14px; padding:20px 24px; margin:10px 0 6px 0; background:#fff;}}
.cm-file {{font-size:0.9rem; color:{MUTED}; word-break:break-all;}}
.cm-row {{display:flex; flex-wrap:wrap; align-items:baseline; gap:10px 26px; margin-top:4px;}}
.cm-class {{font-size:2.3rem; font-weight:750; letter-spacing:-0.01em;}}
.cm-value {{font-size:1.2rem; color:{INK};}}
.cm-chip {{display:inline-block; font-size:0.85rem; padding:3px 10px; border-radius:999px; background:#f3f4f6;
  color:{INK}; margin-right:6px;}}
.cm-note {{font-size:0.9rem; color:#7c4a03; background:#fff7e6; border:1px solid #fde2b3; border-radius:10px;
  padding:8px 12px; margin-top:12px;}}
.cm-info {{font-size:0.9rem; color:#1e3a5f; background:#eef5fc; border:1px solid #cfe2f5; border-radius:10px;
  padding:8px 12px; margin-top:12px;}}
.cm-foot {{font-size:0.82rem; color:{MUTED}; border-top:1px solid {LINE}; margin-top:36px; padding-top:14px;
  line-height:1.6;}}
.cm-foot a {{color:{MUTED};}}
</style>
''', unsafe_allow_html=True)
st.image(str(ASSETS / 'banner.png'), width='stretch')
st.markdown('<div class="cm-lead">Is a metal–organic framework hydrophilic or hydrophobic? Upload CIF files to '
            'predict it.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="cm-info" style="margin:0 0 12px 0"><b>Before uploading.</b> Remove solvent and guest molecules and '
    'resolve disorder: CMoNet was trained on CoRE MOF 2024 ASR (all solvent removed) structures with PACMAN '
    '(DDEC6) charges. Charges in the CIF (_atom_site_charge) are used as given; a CIF without charges gets PACMAN '
    'charges automatically.</div>', unsafe_allow_html=True)

EXAMPLES = sorted((core.ROOT / 'examples' / 'cifs').glob('*.cif'))


def example_label(p):
    m = re.match(r'\d{4}\[(.+?)\]\[(.+?)\]', p.stem)
    e = core.dataset_entry(p.name)
    cls = ('hydrophilic' if e['log10_KH_sim'] >= core.THRESHOLD else 'hydrophobic') if e else ''
    return f'{m.group(1)} · {m.group(2)} net — {cls} · {p.stem}' if m else p.stem


c_up, c_ex = st.columns([3, 2], gap='medium')
files = c_up.file_uploader(f'CIF files (up to {MAX_FILES})', type=['cif'], accept_multiple_files=True)
inputs = [(f.name, f.getvalue()) for f in files or []]
if len(inputs) > MAX_FILES:
    st.warning(f'Only the first {MAX_FILES} files are used. For more structures, use predict.py from GitHub.')
    inputs = inputs[:MAX_FILES]
if not inputs and EXAMPLES:
    labels = {example_label(p): p for p in EXAMPLES}
    pick = c_ex.selectbox('Or try an example (CoRE MOF 2024)', ['—'] + list(labels))
    if pick != '—':
        inputs = [(labels[pick].name, labels[pick].read_bytes())]


def footer():
    st.markdown(
        '<div class="cm-foot">'
        '<b>Cite.</b> S. Yoon, J. Noh, Y. G. Chung, Framework Charges Inform Deep Learning of Metal–Organic Framework '
        'Hydrophobicity through the Pore Electrostatic Potential (submitted). Methods and limits are described in '
        'the paper.<br>'
        '<b>Data and tools.</b> Example structures: CoRE MOF 2024 (G. Zhao et al., <i>Matter</i> 2025, 8, 102140; '
        'dataset <a href="https://doi.org/10.5281/zenodo.15055758">10.5281/zenodo.15055758</a>, CC BY 4.0). '
        'Charges for CIFs without them: PACMAN (G. Zhao, Y. G. Chung, <i>J. Chem. Theory Comput.</i> 2024, 20, '
        '5368).<br>'
        '<b>Note.</b> Predictions are model estimates, not measurements. Files are processed on a public cloud '
        'server; do not upload confidential structures.<br>'
        '© 2026 Sunghyun Yoon and Yongchul G. Chung · MIT License · '
        '<a href="https://github.com/Chung-Research-Group/CMoNet">GitHub</a>'
        '</div>', unsafe_allow_html=True)


signature = tuple(core.file_hash(d) for _, d in inputs)
go_clicked = st.button('Predict water affinity', type='primary', disabled=not inputs,
                       help='Upload CIF files or pick an example, then press to predict.')
if go_clicked:
    st.session_state['ran'] = signature
if not inputs or st.session_state.get('ran') != signature:
    if inputs:
        st.caption(f'{len(inputs)} structure(s) ready. Press "Predict water affinity" to start.')
    footer()
    st.stop()

results = []
bar = st.progress(0.0, text='Starting')
for k, (name, data) in enumerate(inputs):
    bar.progress(k / len(inputs), text=f'{name} ({k + 1}/{len(inputs)}): charges, model input, prediction')
    results.append(run_one(name, data))
bar.empty()
ok = [r for r in results if r['status'] == 'ok']
for r in results:
    if r['status'] != 'ok':
        st.error(f'{r["file"]}: {r["status"]}')

# ---- summary table when there are several structures
if len(results) > 1 and ok:
    rows = []
    for r in ok:
        label, _, agree, borderline = verdict(r)
        rows.append({'Structure': r['file'], 'Prediction': label + (' (borderline)' if borderline else ''),
                     'log10 K_H': round(r['log10_KH'], 2), '±': round(r['std'], 2), 'Models agreeing': f'{agree}/15',
                     'Notes': '; '.join((['in the paper\'s dataset'] if r['entry'] else []) + r['notes'])})
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width='stretch')
    st.download_button('Download results (CSV)', table.to_csv(index=False).encode(), 'cmonet_predictions.csv',
                       'text/csv')
    pick = st.selectbox('Details for', [r['file'] for r in ok])
    res = next(r for r in ok if r['file'] == pick)
elif ok:
    res = ok[0]
else:
    footer()
    st.stop()

# ---- result card (main)
label, color, agree, borderline = verdict(res)
chips = [f'{agree} of 15 models agree', f'charges: {res["charges"]}']
extra = ''
if borderline:
    extra += ('<div class="cm-note">Borderline: the prediction is close to the threshold or the models disagree. '
              'Treat the class as uncertain.</div>')
if res['notes']:
    extra += ('<div class="cm-note">Check the structure: ' + '; '.join(res['notes']) + '. Predictions are made '
              'for the framework as given; remove guests and solvent and resolve disorder for a clean estimate.</div>')
e = res['entry']
if e:
    sim_cls = 'hydrophilic' if e['log10_KH_sim'] >= core.THRESHOLD else 'hydrophobic'
    u = unseen(res)
    extra += (f'<div class="cm-info">This structure is in the paper\'s dataset (CoRE MOF 2024 id {e["coreid"]}). '
              f'Simulated: log<sub>10</sub> K<sub>H</sub> = {e["log10_KH_sim"]:.2f} ({sim_cls}). '
              f'12 of the 15 models were trained on it; the 3 that were not predict {u:.2f}.</div>')
col_card, col_mof = st.columns([3, 2], gap='medium')
col_card.markdown(
    f'<div class="cm-card"><div class="cm-file">{res["file"]}</div>'
    f'<div class="cm-row"><div class="cm-class" style="color:{color}">{label}</div>'
    f'<div class="cm-value">log<sub>10</sub> K<sub>H</sub> = <b>{res["log10_KH"]:.2f}</b> ± {res["std"]:.2f}'
    f' <span style="color:{MUTED};font-size:0.85em">mmol g<sup>−1</sup> Pa<sup>−1</sup></span></div></div>'
    f'<div style="margin-top:10px">' + ''.join(f'<span class="cm-chip">{c}</span>' for c in chips) + '</div>'
    f'{extra}</div>', unsafe_allow_html=True)
with col_mof:
    m1, m2 = st.columns(2)
    mof_bonds = m1.toggle('Bonds', True, key='mof_bonds')
    mof_color = m2.selectbox('Colour', ['Element', 'Partial charge'], key='mof_color', label_visibility='collapsed')
    st.plotly_chart(structure_figure(res, mof_bonds, mof_color), width='stretch', config={'displayModeBar': False})

each = np.asarray(res['each'])
lo = min(-7.0, float(each.min()) - 0.5)
hi = max(1.0, float(each.max()) + 0.5)
fig = go.Figure()
fig.add_vrect(x0=lo, x1=core.THRESHOLD, fillcolor=ORANGE, opacity=0.07, line_width=0)
fig.add_vrect(x0=core.THRESHOLD, x1=hi, fillcolor=BLUE, opacity=0.07, line_width=0)
fig.add_vline(x=core.THRESHOLD, line=dict(color=MUTED, dash='dash', width=1.2))
fig.add_trace(go.Scatter(x=each, y=np.zeros_like(each), mode='markers', marker=dict(size=9, color='#9ca3af',
                         opacity=0.75), hovertemplate='%{x:.2f}<extra>one model</extra>'))
fig.add_trace(go.Scatter(x=[res['log10_KH']], y=[0], mode='markers',
                         error_x=dict(type='constant', value=res['std'], thickness=2, width=8, color=color),
                         marker=dict(size=18, color=color, symbol='diamond'),
                         hovertemplate='mean %{x:.2f}<extra></extra>'))
if e:
    fig.add_trace(go.Scatter(x=[e['log10_KH_sim']], y=[0.45], mode='markers+text', text=['simulated'],
                             textposition='top center', textfont=dict(size=11, color=INK),
                             marker=dict(size=11, color=INK, symbol='x'),
                             hovertemplate='simulated %{x:.2f}<extra></extra>'))
fig.add_annotation(x=lo + 0.08, y=1.12, text='hydrophobic', showarrow=False, xanchor='left', font=dict(color=ORANGE))
fig.add_annotation(x=hi - 0.08, y=1.12, text='hydrophilic', showarrow=False, xanchor='right', font=dict(color=BLUE))
fig.update_layout(height=170, margin=dict(l=8, r=8, t=6, b=40), showlegend=False, plot_bgcolor='white',
                  paper_bgcolor='white',
                  xaxis=dict(range=[lo, hi], showgrid=True, gridcolor='#f1f1f1', zeroline=False,
                             title=dict(text='log10 K_H · mean (◆), 15 models (●)', font=dict(size=12, color=MUTED))),
                  yaxis=dict(visible=False, range=[-0.8, 1.25]))
st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})

if len(results) == 1:
    one = pd.DataFrame([{'Structure': res['file'], 'Prediction': label, 'log10 K_H': round(res['log10_KH'], 3),
                         '±': round(res['std'], 3), 'Models agreeing': f'{agree}/15', 'Charges': res['charges']}])
    st.download_button('Download result (CSV)', one.to_csv(index=False).encode(),
                       f'cmonet_{core.safe_id(res["file"])}.csv', 'text/csv')

# ---- details (secondary)
with st.expander('Pore electrostatic potential (model input)', expanded=False):
    t3d, tslice = st.tabs(['3D view', 'Slices'])
    with t3d:
        x, y, z, rel, acc, ref = volume_data(res['grid'])
        pore_vals = np.abs(rel[acc >= 0.5])
        top = float(np.percentile(pore_vals, 99)) if pore_vals.size else 0.1
        a, b, c, d = st.columns([1.2, 1.8, 1, 1.4])
        mode = a.radio('View', ['Isosurfaces', 'Volume'])
        level = b.slider('Isosurface level |Δφ| (V)', 0.0, round(max(top, 0.02), 3),
                         round(float(np.percentile(pore_vals, 80)) if pore_vals.size else 0.05, 3),
                         step=0.005, disabled=mode != 'Isosurfaces')
        show_pore = c.checkbox('Pore surface', True)
        show_atoms = c.checkbox('Atoms', True)
        show_bonds = c.checkbox('Bonds', True, key='pot_bonds')
        atom_color = d.radio('Atom colour', ['Element', 'Partial charge'])
        st.plotly_chart(field_figure(res, mode, level, show_pore, show_atoms, atom_color, 0, show_bonds),
                        width='stretch')
        st.caption('Red/blue: positive/negative potential in the pore. Drag to rotate.')
    with tslice:
        n = np.load(res['grid'])['n']
        a, b = st.columns([1, 3])
        axis = 'abc'.index(a.radio('Plane normal to', ['a', 'b', 'c'], index=2, horizontal=True))
        index = b.slider('Plane', 0, int(n[axis]) - 1, int(n[axis]) // 2)
        st.plotly_chart(slice_figure(res, axis, index), width='stretch')

with st.expander('Predictions of the 15 models', expanded=False):
    st.dataframe(pd.DataFrame({'model': res['names'], 'log10 K_H': np.round(each, 3)}), hide_index=True)

footer()
