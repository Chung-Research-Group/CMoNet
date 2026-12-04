#!/usr/bin/env python3
"""Instruction 36 R72 follow-up (R72b): train_r72b.py = instr36/code/train_r72.py (R72, unchanged file) + --patch_target:
  accessible_mean (default): patchify's rule (channel sum / number of accessible points of the patch) - identical to R72
  full125: channel sum / 125 (all p^3 = 5^3 points of the patch; points padded beyond the grid edge count as 0 = inaccessible).
  With --grid_mode mask the channel is 1/0, so the target = accessible fraction of the patch (R72: always 1).
Only the patch aux target changes; tokens, valid patches, input, params, seeds, epochs and OOM handling are those of R72.
Asserted exact replacements; instr36/code, stageB/code and revision/code are not modified."""
import importlib.util as _iu, os as _os; from pathlib import Path as _P  # [release: path map]
_s = _iu.spec_from_file_location('release_paths', _P(_os.environ.get('CMONET_ROOT') or next(p for p in _P(__file__).resolve().parents if (p / '.cmonet_root').exists())) / 'cmonet/release_paths.py'); _m = _iu.module_from_spec(_s); _s.loader.exec_module(_m); legacy = _m.legacy  # [release: path map]
from pathlib import Path
SRC = legacy('revision/stageB_final_gcca/instr36') / 'code/train_r72.py'
s = SRC.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep("import data.dataset as _DS   # instruction 36 (R72)\n", '''import data.dataset as _DS   # instruction 36 (R72)
_patchify_orig = _DS.patchify


def _patchify_full125(grid, acc, patch):
    """R72b: same tokens / valid patches as patchify; target = channel sum over all patch**3 points / patch**3."""
    tok, _, valid = _patchify_orig(grid, acc, patch)
    tgt = (tok.reshape(len(valid), tok.shape[1], patch ** 3).sum(axis=2) / float(patch ** 3)).astype(np.float32)
    return tok, tgt, valid
''')
rep("    parser.add_argument('--grid_mode', choices=['potential', 'mask'], default='potential', help='instruction 36 (R72)')\n",
    "    parser.add_argument('--grid_mode', choices=['potential', 'mask'], default='potential', help='instruction 36 (R72)')\n"
    "    parser.add_argument('--patch_target', choices=['accessible_mean', 'full125'], default='accessible_mean', help='instruction 36 (R72b)')\n")
rep("        print('[R72] grid_mode mask: 1 channel (accessible 1 / inaccessible 0), not normalised')\n",
    "        print('[R72] grid_mode mask: 1 channel (accessible 1 / inaccessible 0), not normalised')\n"
    "    if args.patch_target == 'full125':                # instruction 36 (R72b)\n"
    "        assert config.patch_size == 5, config.patch_size\n"
    "        _DS.patchify = _patchify_full125\n"
    "        print('[R72b] patch aux target = channel sum / 125 (accessible fraction for the mask channel)')\n")
s = '# [Instruction 36 R72b copy made by instr36/r72b/code/make_train_r72b.py from %s]\n' % SRC + s
(legacy('revision/stageB_final_gcca/instr36/r72b/code') / 'train_r72b.py').write_text(s); print('ok')
