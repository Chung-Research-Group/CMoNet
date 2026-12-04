#!/usr/bin/env python3
"""Instruction 36 (R72): train_r72.py = stageB/code/train_reg_B.py (stage B regression, unchanged file) + --grid_mode:
  potential (default): the stored path (phi, Ex, Ey, Ez normalised with the split's train statistics) - identical to the original
  mask: grid = 1 channel, accessible point 1 / inaccessible 0 (same 0.5 A grid, same 'accessible' array of the .npz), not
        normalised; tokens = the same patches (>= 1 accessible point, patchify unchanged); patch aux target = patchify's
        channel mean over the accessible points of the patch (unchanged rule); config.in_channels = 1. Nothing else changes.
Asserted exact replacements; stageB/code and revision/code are not modified."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
SRC = legacy('revision/stageB/code/train_reg_B.py')
s = SRC.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('from data.dataset import create_dataloaders\n', '''from data.dataset import create_dataloaders
import data.dataset as _DS   # instruction 36 (R72)


def _load_grid_mask(self, mof_id):
    """R72: accessibility mask as the only grid channel (1 accessible, 0 not), raw 0/1 (no normalisation)."""
    z = np.load(os.path.join(self.grid_dir, f'{mof_id}.npz'), allow_pickle=False)
    acc = z['accessible'].astype(bool)
    return acc[None].astype(np.float32), acc
''')
rep("    args = parser.parse_args()\n\n    config = Config()\n",
    "    parser.add_argument('--grid_mode', choices=['potential', 'mask'], default='potential', help='instruction 36 (R72)')\n"
    "    args = parser.parse_args()\n\n    config = Config()\n")
rep("    run_name = args.run_name\n",
    "    run_name = args.run_name\n"
    "    if args.grid_mode == 'mask':                      # instruction 36 (R72): mask-only grid\n"
    "        assert config.grid_format == 'fixed05' and config.use_grid\n"
    "        config.in_channels = 1; _DS.GraphElectrostaticDataset.load_grid = _load_grid_mask\n"
    "        print('[R72] grid_mode mask: 1 channel (accessible 1 / inaccessible 0), not normalised')\n")
s = '# [Instruction 36 copy made by instr36/code/make_train_r72.py from %s]\n' % SRC + s
(legacy('revision/stageB_final_gcca/instr36/code') / 'train_r72.py').write_text(s); print('ok')
