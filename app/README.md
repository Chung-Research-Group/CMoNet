# CMoNet app

Drop a CIF file in the browser and get the predicted water affinity and a view of the pore electrostatic potential.
Online: https://cmonet.streamlit.app. The app takes up to 5 CIFs at a time and unit cells of at most 2,000 atoms
(`CMONET_APP_MAX_ATOMS`); for many structures or larger cells, use `scripts/predict.py`.

```bash
pip install -r app/requirements.txt   # or, in the CMoNet environment: pip install streamlit plotly
pip install PACMAN-charge             # optional: charges for CIFs without _atom_site_charge
streamlit run app/app.py              # from the repository folder; opens http://localhost:8501
```

For the CIF the app

1. uses the partial charges in `_atom_site_charge`, or assigns PACMAN charges (trained on DDEC6, density derived electrostatic and chemical charges) when there are none (PACMAN
   downloads its model files from GitHub on first use);
2. builds the charged crystal graph and the electrostatic grid (0.5 Å, Ewald, accessible points for a 1.4 Å probe),
   as `scripts/generate_graphs.py` and `scripts/generate_grids.py`;
3. predicts log<sub>10</sub> K<sub>H</sub> of water (mmol g⁻¹ Pa⁻¹) with the 15 trained CMoNet models (5 splits × 3 seeds) and reports
   their mean, standard deviation, and the class (hydrophilic when the mean is −3 or higher).

Results can be downloaded as CSV. The potential is shown as a 3D view of the accessible grid points over the
structure (atoms coloured by element or partial charge) and as planes of the grid.

The models run on a CPU. The grid takes longer for large unit cells. Charges from a different PACMAN version or another
method change the prediction; for the CoRE MOF 2024 structure `2017[Zn][sql]2[ASR]4`, the database charges give
−2.50 and PACMAN 1.4.2 charges −2.48.
