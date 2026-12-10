"""CMoNet app: drop a CIF file, get the predicted water Henry's constant and see the pore electrostatic potential.

Run from the repository folder:
    streamlit run app/app.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

st.set_page_config(page_title='CMoNet', page_icon='💧', layout='wide')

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


def run_one(name, data):
    """Charges (if needed), graph, grid, and prediction of one uploaded CIF; cached by file content."""
    key = core.file_hash(data)
    cache = st.session_state.setdefault('results', {})
    if key in cache:
        return cache[key]
    work = Path(workdir())
    sid = f'{core.safe_id(name)}_{key[:6]}'
    cif = work / f'{sid}.cif'
    cif.write_bytes(data)
    text = data.decode('utf-8', errors='replace')
    res = dict(file=name, id=sid, status='ok', charges='from CIF')
    try:
        n_atoms = len(Structure.from_str(text, fmt='cif'))
        if n_atoms > MAX_ATOMS:
            raise RuntimeError(f'{n_atoms} atoms in the unit cell; the web app takes at most {MAX_ATOMS}. '
                               'Run predict.py from the repository for larger cells.')
        if not core.has_charges(text):
            if not st.session_state.get('use_pacman', True):
                raise RuntimeError('no _atom_site_charge in the CIF, and PACMAN is not available to assign charges')
            cif = core.assign_pacman(cif)
            res['charges'] = 'PACMAN (DDEC6)'
        stats = core.featurize(cif, sid, work)
        mean, std, each = core.predict(models(), [sid], work)[sid]
        res.update(cif=str(cif), grid=str(work / 'grids' / f'{sid}.npz'), log10_KH=mean, std=std, each=each,
                   n_atoms=stats['n_atoms'], accessible=stats['frac_accessible'], seconds=stats['gen_seconds'])
    except Exception as e:  # noqa: BLE001 - shown to the user
        res.update(status=f'failed: {e}')
    cache[key] = res
    return res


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


def field_figure(res, mode, level, show_pore, show_atoms, atom_color, max_points):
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
st.markdown(
    '<h1 style="margin-bottom:0">CMoNet <span style="font-size:0.5em;font-weight:400;color:#555">'
    '<b>C</b>harge-aware <b>M</b>ulti-m<b>o</b>dal neural <b>Net</b>work</span></h1>',
    unsafe_allow_html=True)
st.markdown(
    'Predicts the water affinity of a metal–organic framework, as hydrophilic or hydrophobic, from its crystal '
    "structure and framework partial charges. Upload one CIF file to get the predicted Henry's constant of water.")

with st.sidebar:
    st.header('About')
    st.markdown(
        "**Prediction.** log10 of the Henry's constant of water, K_H (mmol g⁻¹ Pa⁻¹), as the mean of 15 "
        'trained models (5 data splits × 3 seeds). Hydrophilic when the mean is −3 or higher. The spread is the '
        'standard deviation over the 15 models.\n\n'
        '**Charges.** The partial charges in the CIF (_atom_site_charge) are used. CIFs without charges get '
        'PACMAN DDEC6 charges first, as in CoRE MOF 2024 used in the paper.\n\n'
        '**Limits.** One structure at a time, at most 2,000 atoms in the unit cell. For many structures, run '
        "predict.py from the repository. Structures in the paper's dataset were in the training set of most "
        'models.')
    st.divider()
    st.markdown(
        '**Paper.** S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic '
        'Framework Hydrophobicity through the Pore Electrostatic Potential (submitted).\n\n'
        '**Code and data.** [github.com/Chung-Research-Group/CMoNet]'
        '(https://github.com/Chung-Research-Group/CMoNet)')

st.session_state['use_pacman'] = core.pacman_available()
EXAMPLES = sorted((core.ROOT / 'examples' / 'cifs').glob('*.cif'))
c_up, c_ex = st.columns([3, 2])
file = c_up.file_uploader('CIF file (one structure)', type=['cif'])
inputs = [(file.name, file.getvalue())] if file is not None else []
if not inputs and EXAMPLES:
    pick = c_ex.selectbox('…or try an example from CoRE MOF 2024', ['(none)'] + [p.name for p in EXAMPLES])
    if pick != '(none)':
        inputs = [(pick, (core.ROOT / 'examples' / 'cifs' / pick).read_bytes())]
if not inputs:
    st.stop()

name, data = inputs[0]
with st.spinner(f'{name}: charges, graph, grid and prediction...'):
    res = run_one(name, data)

if res['status'] != 'ok':
    st.error(f'{name}: {res["status"]}')
    st.stop()

# ---- result (main)
hydrophilic = res['log10_KH'] >= core.THRESHOLD
label = 'Hydrophilic' if hydrophilic else 'Hydrophobic'
color = '#2166ac' if hydrophilic else '#c0392b'
card = (
    '<div style="border:1px solid #ddd;border-radius:12px;padding:18px 22px;margin:8px 0 4px 0">'
    f'<div style="font-size:0.95em;color:#666;word-break:break-all">{name}</div>'
    '<div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:28px;margin-top:6px">'
    f'<div style="font-size:2.4em;font-weight:700;color:{color}">{label}</div>'
    f'<div style="font-size:1.25em">log<sub>10</sub> K<sub>H</sub> = <b>{res["log10_KH"]:.2f}</b>'
    f' &plusmn; {res["std"]:.2f}</div>'
    '<div style="font-size:1.0em;color:#555">K<sub>H</sub> in mmol g<sup>−1</sup> Pa<sup>−1</sup>; '
    'hydrophilic when log<sub>10</sub> K<sub>H</sub> ≥ −3</div></div>'
    f'<div style="font-size:0.95em;color:#555;margin-top:8px">Charges: {res["charges"]} &nbsp;·&nbsp; '
    f'{res["n_atoms"]} atoms in the unit cell &nbsp;·&nbsp; ± : standard deviation over the 15 models</div></div>')
st.markdown(card, unsafe_allow_html=True)

each = np.asarray(res['each'])
lo = min(-7.0, float(each.min()) - 0.5)
hi = max(1.0, float(each.max()) + 0.5)
fig = go.Figure()
fig.add_vrect(x0=lo, x1=core.THRESHOLD, fillcolor='#c0392b', opacity=0.07, line_width=0)
fig.add_vrect(x0=core.THRESHOLD, x1=hi, fillcolor='#2166ac', opacity=0.07, line_width=0)
fig.add_vline(x=core.THRESHOLD, line=dict(color='#333', dash='dash', width=1.5))
fig.add_trace(go.Scatter(x=each, y=np.zeros_like(each), mode='markers', name='each model',
                         marker=dict(size=9, color='#999', opacity=0.7),
                         hovertemplate='%{x:.2f}<extra>model</extra>'))
fig.add_trace(go.Scatter(x=[res['log10_KH']], y=[0], mode='markers', name='mean',
                         error_x=dict(type='constant', value=res['std'], thickness=2, width=8, color=color),
                         marker=dict(size=18, color=color, symbol='diamond'),
                         hovertemplate='mean %{x:.2f}<extra></extra>'))
fig.add_annotation(x=(lo + core.THRESHOLD) / 2, y=0.85, text='hydrophobic', showarrow=False,
                   font=dict(color='#c0392b'))
fig.add_annotation(x=(core.THRESHOLD + hi) / 2, y=0.85, text='hydrophilic', showarrow=False,
                   font=dict(color='#2166ac'))
fig.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=45), showlegend=False, plot_bgcolor='white',
                  xaxis=dict(range=[lo, hi], showgrid=True, gridcolor='#eee', zeroline=False,
                             title='log10 K_H (mmol g⁻¹ Pa⁻¹): mean (diamond) and the 15 models (grey)'),
                  yaxis=dict(visible=False, range=[-1, 1.2]))
st.plotly_chart(fig, width='stretch')

table = pd.DataFrame([{'file': name, 'log10_KH_pred': round(res['log10_KH'], 3),
                       'spread_15_models': round(res['std'], 3), 'class': label.lower(),
                       'charges': res['charges'], 'atoms': res['n_atoms']}])
st.download_button('Download result (CSV)', table.to_csv(index=False).encode(),
                   f'cmonet_{core.safe_id(name)}.csv', 'text/csv')

# ---- details (secondary)
with st.expander('Pore electrostatic potential: the grid that CMoNet reads', expanded=False):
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
        atom_color = d.radio('Atom colour', ['Element', 'Partial charge'])
        st.plotly_chart(field_figure(res, mode, level, show_pore, show_atoms, atom_color, 0), width='stretch')
        st.caption(f'Δφ: electrostatic potential of the framework charges minus its mean over the pore '
                   f'({ref:+.3f} V). Isosurfaces: red Δφ = +level, blue Δφ = −level. Volume: stronger colour '
                   'where |Δφ| is larger. Grey: surface of the space accessible to a 1.4 Å probe. '
                   'Drag to rotate, scroll to zoom.')
    with tslice:
        n = np.load(res['grid'])['n']
        a, b = st.columns([1, 3])
        axis = 'abc'.index(a.radio('Plane normal to', ['a', 'b', 'c'], index=2, horizontal=True))
        index = b.slider('Plane', 0, int(n[axis]) - 1, int(n[axis]) // 2)
        st.plotly_chart(slice_figure(res, axis, index), width='stretch')

with st.expander('Predictions of the 15 models', expanded=False):
    names = [m[0] for m in models()]
    st.dataframe(pd.DataFrame({'model': names, 'log10 K_H': np.round(each, 3)}), hide_index=True)
