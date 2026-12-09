"""CMoNet app: drop CIF files, get the predicted water Henry's constant and see the pore electrostatic potential.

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
                raise RuntimeError('no _atom_site_charge in the CIF (turn on PACMAN charges in the sidebar)')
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
st.title('CMoNet')
st.caption('Charge-aware Multi-modal neural Network: water affinity of metal–organic frameworks from the framework '
           'partial charges')

with st.sidebar:
    st.header('Settings')
    st.session_state['use_pacman'] = st.toggle(
        'Assign PACMAN charges when a CIF has none', value=True, disabled=not core.pacman_available(),
        help='CIFs without _atom_site_charge get PACMAN DDEC6 charges (pip install PACMAN-charge). '
             'The paper used the PACMAN charges of CoRE MOF 2024.')
    if not core.pacman_available():
        st.warning('PACMAN is not installed: only CIFs with _atom_site_charge can be used.')
    max_points = st.slider('Points in the "Points" view', 2000, 60000, 20000, 2000)
    st.divider()
    st.markdown(
        '**Prediction.** log10 of the Henry\'s constant of water, K_H (mmol g⁻¹ Pa⁻¹), as the mean of the 15 '
        'trained models (5 data splits × 3 seeds); hydrophilic when the mean is −3 or higher. The spread is '
        'the standard deviation over the 15 models.\n\n'
        '**Potential.** Ewald electrostatic potential of the framework charges on a 0.5 Å grid, at the points '
        'accessible to a 1.4 Å probe — the grid that CMoNet reads.\n\n'
        'Structures in the paper\'s dataset were in the training set of most models.')
    st.divider()
    st.markdown(
        '**Paper.** S. Yoon, J. Noh, Y. G. Chung. Framework Charges Inform Deep Learning of Metal–Organic '
        'Framework Hydrophobicity through the Pore Electrostatic Potential (submitted).\n\n'
        '**Code and data.** [github.com/Chung-Research-Group/CMoNet]'
        '(https://github.com/Chung-Research-Group/CMoNet)')

EXAMPLES = sorted((core.ROOT / 'examples' / 'cifs').glob('*.cif'))
file = st.file_uploader('Drop a CIF file here (one structure at a time)', type=['cif'])
inputs = [(file.name, file.getvalue())] if file is not None else []
if not inputs and EXAMPLES:
    pick = st.selectbox('…or try an example from CoRE MOF 2024', ['(none)'] + [p.name for p in EXAMPLES])
    if pick != '(none)':
        inputs = [(pick, (core.ROOT / 'examples' / 'cifs' / pick).read_bytes())]
if not inputs:
    st.info('Drop one CIF file. CIFs with _atom_site_charge (for example CoRE MOF 2024) are used as they are; '
            'others get PACMAN charges first. For many structures, run predict.py from '
            '[the repository](https://github.com/Chung-Research-Group/CMoNet).')
    st.stop()

rows = []
progress = st.progress(0.0, text='Running')
for k, (name, data) in enumerate(inputs):
    progress.progress(k / len(inputs), text=f'{name}: charges, graph, grid, prediction')
    rows.append(run_one(name, data))
progress.empty()

ok = [r for r in rows if r['status'] == 'ok']
table = pd.DataFrame([{
    'file': r['file'],
    'log10 K_H (pred.)': round(r['log10_KH'], 3) if r['status'] == 'ok' else None,
    'spread (15 models)': round(r['std'], 3) if r['status'] == 'ok' else None,
    'class': ('hydrophilic' if r['log10_KH'] >= core.THRESHOLD else 'hydrophobic') if r['status'] == 'ok' else '',
    'charges': r['charges'],
    'atoms': r.get('n_atoms'),
    'accessible fraction': round(r['accessible'], 3) if r['status'] == 'ok' else None,
    'status': r['status'],
} for r in rows])

st.subheader('Predictions')
st.dataframe(table, hide_index=True, width='stretch')
st.download_button('Download CSV', table.to_csv(index=False).encode(), 'cmonet_predictions.csv', 'text/csv')

if ok:
    st.subheader('Pore electrostatic potential')
    pick = st.selectbox('Structure', [r['file'] for r in ok])
    res = next(r for r in ok if r['file'] == pick)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('log10 K_H', f'{res["log10_KH"]:.2f}', help='mean of the 15 models')
    c2.metric('Class', 'hydrophilic' if res['log10_KH'] >= core.THRESHOLD else 'hydrophobic')
    c3.metric('Spread', f'± {res["std"]:.2f}')
    c4.metric('Charges', res['charges'])

    t3d, tslice, tmodels = st.tabs(['3D view', 'Slices', '15 models'])
    with t3d:
        x, y, z, rel, acc, ref = volume_data(res['grid'])
        pore_vals = np.abs(rel[acc >= 0.5])
        top = float(np.percentile(pore_vals, 99)) if pore_vals.size else 0.1
        a, b, c, d = st.columns([1.3, 1.6, 1, 1.4])
        mode = a.radio('View', ['Isosurfaces', 'Volume', 'Points'], horizontal=False)
        level = b.slider('Isosurface level |Δφ| (V)', 0.0, round(max(top, 0.02), 3),
                         round(float(np.percentile(pore_vals, 80)) if pore_vals.size else 0.05, 3),
                         step=0.005, disabled=mode != 'Isosurfaces')
        show_pore = c.checkbox('Pore surface', True, disabled=mode == 'Points')
        show_atoms = c.checkbox('Atoms', True)
        atom_color = d.radio('Atom colour', ['Element', 'Partial charge'])
        st.plotly_chart(field_figure(res, mode, level, show_pore, show_atoms, atom_color, max_points), width='stretch')
        st.caption(f'Δφ: electrostatic potential of the framework charges minus its mean over the pore '
                   f'({ref:+.3f} V); a constant shift of φ does not change the forces on a molecule. '
                   'Isosurfaces: red Δφ = +level, blue Δφ = −level. Volume: stronger colour where |Δφ| is larger. '
                   'Grey: surface of the space accessible to a 1.4 Å probe. Drag to rotate, scroll to zoom.')
    with tslice:
        n = np.load(res['grid'])['n']
        a, b = st.columns([1, 3])
        axis = 'abc'.index(a.radio('Plane normal to', ['a', 'b', 'c'], index=2, horizontal=True))
        index = b.slider('Plane', 0, int(n[axis]) - 1, int(n[axis]) // 2)
        st.plotly_chart(slice_figure(res, axis, index), width='stretch')
    with tmodels:
        names = [m[0] for m in models()]
        st.dataframe(pd.DataFrame({'model': names, 'log10 K_H': np.round(res['each'], 3)}), hide_index=True)
